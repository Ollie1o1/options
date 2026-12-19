# Do Hyperliquid liquidation clusters and key highs and lows draw price, going forward? — REGISTRATION

**Frozen 2026-12-08, before any snapshot was stored.** A forward study: no outcome may be read before **2027-06-01**.
Until then only counts (snapshots, coins, weeks, clusters) are shown. Paper only.

## Why

Liquidation levels and the order book are what the user watches most, and neither has free history. Hyperliquid is the
exception for liquidations: every account's positions and liquidation prices are public, so the map is a count, not an
estimate. It covers Hyperliquid only; Binance and Bybit positions are invisible, and the screen says so.

## The liquidation map (`src/crypto_desk/liq_map.py`, the same code the Levels screen runs)

- **Accounts:** from Hyperliquid's public leaderboard, the 300 with the largest account value and the 900 with the largest
  weekly volume not already chosen. Each account's open positions are read with `clearinghouseState`.
- **Coverage:** the sampled position value in a coin over that coin's Hyperliquid open interest, shown on every map. When
  this was registered the sample held 41% to 49% of open interest in BTC, ETH, SOL and HYPE.
- **Bins:** 0.25 ATR wide (ATR from Hyperliquid daily bars), out to 6 ATR on each side of the price. Long liquidations
  below the price, short liquidations above it; a position whose liquidation price is on the wrong side, or that has
  none, is not binned.
- **Cluster:** a bin holding at least 1% of the coin's Hyperliquid open interest and at least $250k; it sits at the
  value-weighted mean liquidation price of its positions.

## Snapshots

The first map per coin per UTC day is stored (`liq_map_snapshots` in `data/crypto_market.db`): the time, price, ATR,
open interest and coverage, every cluster, every draw from `levels.py`, the H1 control grid (0.5 to 6 ATR each side), and
the order book walls (`orderbook.py`), each with the registered Odds model's 7-day touch probability. A snapshot is
stored whenever the desk builds a Levels screen, and by the nightly crypto capture task if it is installed. Without a
task the sample only grows on days the desk is opened, so the weeks will be uneven.

## Statistic

The same as H1 of `docs/PREREG_CRYPTO_LEVELS_20261208.md`, on BTC, ETH and SOL (the coins the Odds model covers):

- **Outcome:** touched within the 168 hours after the snapshot, judged from Hyperliquid 1-hour highs and lows. A snapshot
  without all 168 hours is left out.
- **Excess** = touched minus the model's touch probability. Cells are (UTC week, side, model probability in tenths). The
  weekly D is the cluster-weighted mean over cells holding clusters and controls of [mean excess of the clusters minus
  mean excess of the controls]. The statistic is the mean of D over weeks; t = mean / (sd / sqrt(weeks)).
- **Reading for clusters:** **DRAW** if the mean is at least +0.03 and t at least 2.24; **REPEL** if at most -0.03 and t
  at most -2.24; otherwise **NO DIFFERENCE**.
- **Reported, cannot change the reading:** the same statistic for draws (a forward replication of H1), for structural
  order book shelves (10 or more orders), and for clusters by side.

## Read date and minimum sample

Read on or after 2027-06-01 if there are at least 12 distinct weeks containing a cluster and at least 60 cluster
instances. Otherwise read on the first day of the first month in which both hold. One read.

## Effect on the desk

Until the read, clusters are drawn as Hyperliquid's own count of where positions are liquidated, labelled unchecked,
with the model's touch odds next to each, and they never change a lean, a size or a ranking. DRAW would allow the screen
to say clusters were touched more often than volatility alone says. Any use as a trade trigger needs its own registration.

**Estimator:** to be written before the read date, from this registration.
**Result:** `docs/RESULT_CRYPTO_LIQ_MAP_FORWARD_20270601.md`.

## Amendment 2026-12-16: sequential reads

`crypto-liq-map-forward`: joins the two-week reads before its first possible tested look; no read after 2027-06-01. See `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`. The text above is left as registered.

## Estimator note 2026-12-18 (written before any outcome was computed)

The estimator is `src/crypto_desk/liq_map_forward.py`, through `levels_study.weekly_diff` and `read_weekly` (the H1 code).
Only counts were read while writing it (1 snapshot on the computer it was written on); its tests use synthetic data. The
registration left these open, and they are fixed here:

- **The 168 hours** are the 168 one-hour bars that open at or after the snapshot. The bar containing the snapshot time is
  left out because part of it came before the snapshot.
- **A level without a stored touch probability** has no excess and is left out.
- **Weeks** are UTC weeks starting Monday.
- **The minimum sample** counts only snapshots whose 168 hours have passed.
- **Structural order book shelves** are walls classified `structural_shelf`.
- **The two-week reads** (`src/interim_reads.py`, study `crypto-liq-map-forward`) use z = t, two-sided like the
  registered reading. `|mean| >= 0.03` and `|t| >= 2.24` stay pass conditions, so the spending bar can only make the read
  stricter than registered, never looser.
