# Does a narrower recent price range improve breakout forecasts?

## Protocol fixed before reading results

This follow-up uses the EMA study's exact universe, observation grid, target, training window, 2023 gap,
2024–2026 holdout, distance-to-high and volatility baseline, and Brier score. [EMA study protocol](EMA_BREAKOUT_STUDY.md)

An observation is compressed when the range of the last five **closing prices**, including the observation close,
is at most half the range of the last 20 closing prices. A flat 20-session range is uncompressed for this test.
Split each baseline group once by that condition and keep the existing rule that subgroups with fewer than 100
training rows use their unsplit baseline estimate. Evaluate the same one condition at the 5, 10, and 20-session
horizons. There is no search over lookbacks or thresholds.

Use an adjusted 98.33% interval for each of three comparisons, with the EMA study's 3,000 four-week block
resamples. The fixed threshold for further research is a relative Brier improvement of at least 1%, an interval
above zero, and positive differences in both 2024 and 2025–26. The retained universe is the current cache, so this
test measures historical group forecast accuracy in that dataset. The registered selector study proceeds under
its existing protocol and schedule.

Run `python -m scripts.study_ema_breakouts --feature range --out configs/range_compression_study.json`.

## Results with cached data through November 24, 2026

Range compression fell below the follow-up threshold at all three horizons in the 375-symbol cache.
The largest estimated reduction in error was 0.065%, and each adjusted interval included zero.

| Forecast sessions | Less forecast error | Adjusted interval | Held-out observations |
|---|---|---|---|
| 5 | +0.009% | −0.067% to +0.081% | 46,360 |
| 10 | +0.035% | −0.053% to +0.123% | 46,021 |
| 20 | +0.065% | −0.027% to +0.165% | 45,451 |
