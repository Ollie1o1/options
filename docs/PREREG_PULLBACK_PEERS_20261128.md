# Does the shares pullback rule pick better stocks than same-sector peers? — REGISTRATION

**Frozen 2026-11-28, before any peer outcome was computed.** Committed on its own before the estimator ran.
Historical paper comparison; no promotion or real-money authority.

## What has already been seen

- `docs/RESULT_EQUITY_PULLBACKS_20261124.md`: the rule's absolute holdout return was positive and its excess over
  SPY over the same days was not distinguishable from zero. That benchmark mixes stock selection with sector
  exposure. No same-sector, same-date peer outcome has been computed.

## Signals (unchanged rule)

- `scripts/backtest_equity_pullbacks.py::simulate_symbol_pullbacks` on `data/equity_ohlcv.db` (adjusted closes),
  exactly as `run_on_ohlcv_db` calls it: signal at close `t`, entry at close `t+1`, its own exit rule, exit at
  the next close, 10 bps round trip, the existing earnings exclusion from `data/dolt_options.db::earnings_cal`.
- Primary window: signals on or after **2023-01-24** (the locked holdout start) through the last bar in the
  cache. Secondary: **2018-10-01..2022-12-31**, reported separately with no authority.
- Only tickers with a sector ETF in `src/data_fetching.py::SECTOR_MAP` that is not SPY, and that are not
  themselves ETFs, are compared. Others are counted as `no_sector`.

## Peers (information available at the signal close `t`)

- Same sector ETF, not the signal ticker, not itself signalling on `t`, with: close[t] ≥ $10; 20-session median
  dollar volume ≥ $20M; at least 252 prior sessions; no >45% daily jump in the trailing 20 sessions; no known
  earnings in `[t, t + 10 calendar days]`; closes on the signal's entry and exit dates with no >45% jump
  between them.
- **Primary peer set**: the three eligible peers with trailing 60-session realised volatility closest to the
  signal stock's (ties alphabetical). **Secondary peer set**: the same, restricted to peers that also meet the
  rule's trend conditions (close > SMA200 and positive 12-1 momentum) but did not pull back.
- Peer outcome = equal-weight mean of `exit/entry − 1 − 0.0010` over the **signal's own entry and exit dates**.
  A signal with no eligible peer is `no_peer` and stays in the counts.

## Statistic

- Per trade `x = r_signal − r_peer`. Average within signal entry date, then equally across dates.
- 95% **moving-block interval over the exchange-session grid of entry dates** (blocks of 10 sessions, the rule's
  maximum hold), keeping dates with no comparable trade so blocks do not join distant dates. Fixed seed.
- Reported alongside: dates and trades compared, signal and peer mean returns, share of trades beating their
  peers, 10th-percentile `x`, missing outcomes by reason, per-year means, and the secondary peer set.
- **Reading**: a lower bound above zero means the rule's picks beat comparable same-sector stocks over the same
  days in this sample. Otherwise selection is not distinguishable from sector exposure. Scope: the ~375-name
  cache, these dates, 10 bps round trip.

**Estimator:** `scripts/paper_pullback_peers.py` (`opt --json lab study pullback-peers --out audit.json`).
**Result:** `docs/RESULT_PULLBACK_PEERS_20261128.md`.
