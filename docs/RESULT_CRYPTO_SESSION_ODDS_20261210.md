# Do the 4-hour to 7-day session odds come true? — RESULT

**Run once on 2026-12-10** under `docs/PREREG_CRYPTO_SESSION_ODDS_20261210.md` (report
`reports/crypto_session_odds_20261210T152958.json`). Binance USDT perps, hourly bars from 15-minute klines, one origin a
day from 2020-11-01 to 2022-06-23 and 2023-07-01 to 2026-11-23 (1,842 origins a coin; the intraday levels holdout was
never tallied). Paper only.

## Reading: FAILED — the ranges are too narrow

Both primary coins fail the band rule at 24 and 72 hours; the eight other coins fail the same way. Touch odds still beat
counting the last 30 days, so the model knows something; it understates how far crypto moves.

| | 24h 50% | 24h 80% | 24h 95% | 72h 50% | 72h 80% | 72h 95% | Touch Brier skill vs counting (24h+72h) |
|---|---|---|---|---|---|---|---|
| BTC | 49.9% ok | 76.4% (tol ±2.3) | 90.7% (±1.3) | 45.2% ok | 71.3% (±4.0) | 90.0% (±2.2) | +2.4% [+0.8%, +3.9%] |
| ETH | 49.0% ok | 75.6% (±2.3) | 91.6% (±1.3) | 44.4% (±5.0) | 72.0% (±4.0) | 89.3% (±2.2) | +1.8% [+0.0%, +3.4%] |

The misses are on both sides about equally (BTC 72h: 14.4% of closes below the 80% band, 14.3% above), so this is
width, not direction. It grows with the horizon: at 7 days the 80% band held 69% and the 95% band 88%. At 4 hours the 50%
and 80% bands were fine; only the 95% band was short (93%).

**Where it matters most: small touch chances.** BTC and ETH pooled, all horizons:

| Model said | 0-10% | 10-20% | 20-30% | 30-40% | 40-50% | 50-60% | 60-70% | 70-80% | 80-90% | 90-100% |
|---|---|---|---|---|---|---|---|---|---|---|
| Model mean | 4.1% | 14.8% | 24.9% | 34.9% | 45.0% | 54.9% | 64.8% | 74.5% | 83.9% | 91.8% |
| Happened | 10.7% | 21.9% | 32.6% | 40.6% | 50.1% | 58.6% | 67.3% | 74.7% | 82.1% | 90.8% |

A distant price the model gives a 4% chance was reached 11% of the time: roughly **two to three times** as often at the
low end. This includes the liquidation-touch chances the Levels screen shows for 3x to 20x.

## Target before stop (reported, cannot change the reading)

Among trades that reached their stop or target within the horizon:

| BTC | stop / target | long: happened | short: happened | geometry |
|---|---|---|---|---|
| 24h | 1% / 3% | 20.6% | 21.7% | 25% |
| 24h | 2% / 2% | 48.5% | 51.5% | 50% |
| 24h | 3% / 1% | 78.3% | 79.4% | 75% |
| 72h | 2% / 6% | 19.4% | 20.6% | 25% |
| 72h | 4% / 4% | 50.3% | 49.7% | 50% |
| 72h | 6% / 2% | 79.4% | 80.6% | 75% |

ETH is the same shape (1%/3% at 24h: 21.9% and 24.4%). Equal-distance trades split 50/50: no lean either way. With a time
limit, a far target comes first **less often than the pure geometry says** (about 20% instead of 25% for a 3R trade),
because paths heading for it often run out of time before reaching either level.

**A flaw in this table, stated plainly:** the estimator's "model" column is the model's unconditional chance of the target
coming first *including* trades that hit neither level (BTC 24h 1%/3%: 15.1%), while "happened" counts only trades that
were decided. The two are not comparable, so the Brier scores printed for that column in the report are not a fair
comparison of the model with the geometry and are not used here. The plan card itself shows the model's share among
decided trades, which is the comparable number; it was not checked by this run.

## Effect on the desk (as registered)

- The session odds keep their model (changing it after seeing this would be a new question), labelled **FAILED: too
  narrow** on the Levels screen, the plan card and Trade Lab. The plan card leans on the geometry number and says the
  model's no-lean odds are rough.
- Read the screen's 4h to 7-day stop and liquidation-touch chances as **too low**, roughly two to three times too low for
  small chances. A wider model (longer fit window or fatter tails) is a natural next question; it needs its own
  registration and fresh data (from 2026-12-07 forward, or before 2020-11).
- No direction is forecast; nothing is ranked or sized up.

**Data now spent:** Binance 15-minute klines of the ten coins, 2020-10-02..2022-06-30 and 2023-06-01..2026-11-30 (fit
windows and outcomes), for 4-hour to 7-day move-size and touch calibration.
