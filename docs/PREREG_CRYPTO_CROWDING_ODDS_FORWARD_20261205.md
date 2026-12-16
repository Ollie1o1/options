# Does extreme crypto crowding precede wider 7-day moves than Crypto Odds expect? — PREREGISTRATION

**Registered:** 2026-12-05
**Study ID:** `crypto-crowding-odds-forward`
**Status:** LOCKED until **2027-06-01**
**Estimator:** `src/crypto_desk/crowding_forward.py` (`record` nightly, `read` locked until 2027-06-01)
**Data window:** Forward daily UTC origins for `BTC`, `ETH`, and `SOL` starting **2026-12-07** through **2027-05-31** (all historical Hyperliquid funding/OI samples were spent by `crypto-playbooks` and `crypto-microstructure`).

## Question

Do days with extreme perpetual-futures crowding on Hyperliquid precede 7-day moves outside the Crypto Odds 80% and 95% ranges (in either direction) more often than uncrowded days?

## Signal & Point-in-Time Rules

1. **Nightly archive:** `src/crypto_desk/crowding_archive.py` stores daily zero-key snapshots into `data/crypto_crowding_archive.db` (Hyperliquid funding, predicted funding, OI, mark-oracle basis, ±2% L2 depth, cross-venue funding spread, Deribit DVOL/term slope/25d RR, US spot ETF flows, Coinbase premium, stablecoin peg deviation, and BTC fee congestion).
2. **Primary crowding rule (strictly point-in-time):** A coin-day is flagged `crowded` when any of the following hold using snapshots strictly up to the origin:
   - `|hl_funding_ann| >= 30%` annualized, OR
   - `|hl_funding_ann|` is at or above its trailing 60-day 90th percentile (requires `>= 20` prior days), OR
   - 7-day Hyperliquid OI USD growth `>= +20%`.
3. **Baseline Odds logged at origin:** 7-day 80% and 95% log-return bands from `src/crypto_desk/odds_model.forecast` using Bitstamp daily bars strictly before the origin, written to `data/crypto_crowding_forward_log.jsonl`.
4. **Lock:** `read` raises `ReadLocked` before `2027-06-01`. Secondary microstructure fields (L2 depth, Deribit term slope, ETF flows) are archived for descriptive display now and future preregistered tests, not mined in the primary test.

## Pass / Fail Rule

Compare 7-day 80% band breach rates (`crowded - uncrowded`) pooled across BTC, ETH and SOL using a 10,000-draw origin-date-clustered bootstrap 95% CI (`BOOT_SEED = 20261207`); 95% band breach rate is reported alongside.

- **PASS:** 80% breach-rate difference 95% CI lower bound `> 0` with at least 20 crowded coin-days.
- **Effect on the desk:** Display-only `[UNCHECKED]` warning until 2027-06-01. If PASS, authorizes registering a crowding-widened leverage/liquidation Odds adjustment.

## Amendment 2026-12-16: sequential reads

`crypto-crowding-odds-forward`: read every two weeks under its pass bar from 2026-12-16. See `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`. The text above is left as registered.
