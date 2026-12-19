# Do the four Option B crypto playbooks earn after costs? — REGISTRATION

**Frozen 2026-11-29, before any multi-day crypto outcome was computed by this code.** Committed on its own before
the estimator ran. Historical test plus a forward shadow sample; no real-money authority.

## What has already been seen

- `docs/LEVERAGE_JOURNAL.md`: 5m/15m perp strategies passed 0 of 6 out-of-sample windows. That result is about
  intraday scalping and is not reused here.
- Phases 1–3 unit tests use synthetic prices only. The live audit of 2026-11-30 (UTC) read current quotes, funding,
  order books and Kalshi/Deribit probabilities. It computed no playbook return.
- Candles were downloaded to size the study. Only liquidity (trailing dollar volume) was read from them.

## Rules (fixed, nothing fitted)

Exactly as coded in `src/crypto_desk/validation.py` at the commit that adds this file, with default parameters:

| Playbook | Signal (bar close `t`) | Entry | Exit |
|---|---|---|---|
| `xsect_momentum` (1d) | top / bottom decile of 3/7/14/30-day return over RV20 plus strength vs BTC; no shorts in a BTC bull regime | open `t+1` | 2.5 ATR stop (tighter when crowded) or 5 days |
| `funding_carry` (1d) | trailing 24h and 72h funding ≥ 25% APR; long spot, short 2x perp, max 5 | open `t+1` | 24h funding ≤ 0 or yield < 4.5%, 21 days, or 75% of the way to liquidation |
| `oi_washout_reversal` (4h) | ≥10% OI drop in 24h, ≥4% flush, volume and wick exhaustion, funding ≤ 0, closed-bar reclaim | open `t+1` | stop under the wick, 2R target, or 2 days |
| `neg_funding_squeeze` (1d) | 24h funding ≤ −20% APR, above 20/50-day EMA, stronger than BTC, OI +3% over 2 days | open `t+1` | 2 ATR stop, 2.2R target, or 4 days |

## Sample

- Every Hyperliquid perp with candles, **including delisted coins** (two, FRIEND and STRAX, return no candles). A
  coin is eligible on a day only if its trailing 14-day mean dollar volume is at least **$5M** that day.
- Daily candles from 2024-06-13, last complete bar 2026-11-29. Train slice 200 days (indicator warm-up only), embargo
  3 days, **34 consecutive 20-day test blocks**, about 680 out-of-sample days. The washout playbook uses 4h candles
  over the same dates as far as Hyperliquid serves them.
- Hourly Hyperliquid funding is accrued print by print. Open interest is Bybit's public 4h series, a cross-venue
  proxy; coins without it are excluded from the two OI playbooks.
- Carry price PnL is the change in Hyperliquid's hourly premium over oracle. Coins without a price-matched Hyperliquid
  spot pair (today's list) pay DEX swap costs.

## Costs

Tier 0 fees. Maker path: passive entry, passive exit, but taker fee plus slippage on every stop. Taker path: fees and
liquidity-tiered slippage both ways. A 2x-cost stress is reported for both.

## Statistic and reading

Per playbook: the daily marked-to-market out-of-sample net return series on the maker path, its one-sided t, the mean
net bps per trade on both paths, the 2x stress, drawdown and the share of passing test blocks.

- **LEAD** requires all of: t ≥ 1.645, taker mean > 0, ≥ 65% of blocks positive, Sharpe ≥ 0.75, 2x-cost mean > 0 with
  Sharpe ≥ 0.25 and ≥ 50% of blocks positive, drawdown < 35%. `VALIDATED` is not reachable from history.
- **DEAD** if the maker mean or Sharpe is ≤ 0, fewer than half the blocks are positive, or drawdown ≥ 60%.
- Anything else is **SPECULATIVE**.
- Four playbooks are read at once, so one LEAD by chance has roughly a 1-in-6 probability. A LEAD earns forward
  tracking only. Power: with 680 days the design detects an annual Sharpe of about 1.8 with 80% power, so
  SPECULATIVE means "too small to see here", not "no effect".
- One run. Parameters are not adjusted after reading, and this grid is then spent.

## Effect on the desk

The scoreboard feeds live tickets: DEAD playbooks are gated `STRATEGY_DEAD`, and expected value uses the mean gross
edge shrunk by its entry-clustered standard error (zero when the standard error exceeds the mean).

## Forward shadow sample

From the first scan after this commit, every signal is logged in the `shadow` book of `data/crypto_paper.db` by rule,
with no discretion, one live position per playbook and coin. Fills need a trade-through, stops beat targets inside a
bar, and funding is charged hourly. **Read date 2027-06-01**, and only for playbooks with at least 30 closed trades
over at least 12 entry weeks. Before that date only counts may be shown. A playbook is confirmed if its
entry-week-clustered mean net return is positive with one-sided t ≥ 1.645.

**Estimator:** `src/crypto_desk/study.py` (`opt crypto validate`).
**Result:** `docs/RESULT_CRYPTO_PLAYBOOKS_20261129.md`.

## Pre-run data note (2026-11-30, committed before the estimator ran)

The rules, sample, costs and thresholds above are unchanged. A coverage audit that read timestamps, volumes and price
levels, and computed no playbook return, found input errors, which were corrected first:

- A failed Bybit page could be recorded as a finished open-interest download. It now raises. No coin had been affected.
- Bybit's `PURRUSDT` is a different asset with the same ticker, so PURR has no open interest and is excluded from the two
  OI playbooks. PUMP, JELLY and LAYER are read under Bybit's own symbols. Daily closes of every other coin with open
  interest match Hyperliquid's (MEGA and XPL diverge only around their launch).
- 13 eligible coins have no Bybit history (AI16Z, FET, FTM, IP, LAUNCHCOIN, MKR, OM, OMNI, PROMPT, TON, TST, VINE, YZY),
  as registered; most are contracts Bybit has closed, so the two OI playbooks keep some survivorship.
- Hyperliquid serves zero-volume candles from before a coin was listed. They supply indicator history only: a coin cannot
  be eligible until its real 14-day volume clears the floor.
- `validation.py` gained one stored field (`window_returns`) after the registration commit. It is reporting only.

## Amendment 2026-12-16: sequential reads

`crypto-playbooks-forward`: joins the two-week reads before its first possible tested look; no read after 2027-06-01. See `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`. The text above is left as registered.

## Estimator note for the forward shadow sample, 2026-12-18 (written before any shadow outcome was computed)

The estimator is `src/crypto_desk/playbooks_forward.py`. Only counts were read while writing it; its tests use synthetic data.

- **Net return of a trade** = its realized net PnL as the shadow book booked it (fees, slippage, funding) over its entry
  notional (filled quantity times entry price).
- **Entry-week-clustered mean** = the mean over trades, with a cluster-robust (CR1) standard error by UTC entry week
  (Monday start); t = mean / SE.
- **Only the four registered playbooks are read.** Other playbooks in the shadow book are not part of this study.
- **Each playbook is its own two-week read** (`crypto-playbooks-forward:<playbook>` in `src/interim_reads.py`). The test
  uses z = t, and a pass also needs a positive mean. The amendment's spending bar (1.96 or higher at the final read)
  replaces the registered 1.645, which makes the read stricter.
