# Result: does the shares pullback rule pick better stocks than same-sector peers?

**Registration:** [PREREG_PULLBACK_PEERS_20261128.md](PREREG_PULLBACK_PEERS_20261128.md) (committed before the estimator ran).
**Estimator:** `scripts/paper_pullback_peers.py` · audit: `opt --json lab study pullback-peers --out audit.json` · aggregates: `configs/pullback_peers_study.json`.
**Scope:** `data/equity_ohlcv.db` (adjusted closes, cache through 2026-11-24), 249 stocks with a sector ETF in
`SECTOR_MAP`, the unchanged `equity_pullback` rule, 10 bps round trip. Historical paper comparison.

## Verdict

**On the locked holdout, the rule's picks are not distinguishable from comparable same-sector stocks.** The point
estimate is positive and the interval includes zero. Against peers that were also in uptrends but did not pull
back, the difference is about zero.

| Holdout 2023-01-24..2026-11-24 | Signal minus peers, per trade | 95% moving-block interval by entry date |
|---|---:|---:|
| Primary: 3 nearest-volatility same-sector peers | +0.12% | −0.06% to +0.30% |
| Secondary: same, peers also in an uptrend | −0.01% | −0.19% to +0.17% |

- 3,661 holdout signals on 735 entry dates. All had primary peers; 29 lacked an uptrend peer (`no_peer`).
- Mean signal return +0.36% per trade vs peers +0.22%. Signals beat their peers 54.9% of the time, and the
  10th-percentile difference was −4.03%.
- Per-year primary means: 2023 +0.13%, 2024 +0.14%, 2025 +0.15%, 2026 +0.11%.
- 3,503 signals from tickers without a mapped sector were not compared (counted in the audit).

## Train window 2018-10-01..2022-12-31 (no authority)

Primary +0.26% [+0.04%, +0.48%] on 685 entry dates. Uptrend peers +0.20% [−0.03%, +0.42%]. Earlier sector-free
results were read on this window, so it cannot confirm the holdout.

## How to read it

- Most of the rule's absolute return is shared with similar stocks in the same sector on the same days.
- The uptrend-peer comparison isolates the pullback condition. It adds nothing measurable over simply holding
  uptrending sector peers for the same days.
- Not tested: the survivorship-free broad universe (`squeeze_prices.db` has no sector map), other peer matches,
  or costs beyond 10 bps.
