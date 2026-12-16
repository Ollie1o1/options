# Do daily long momentum pullbacks earn after costs going forward? — REGISTRATION

**Frozen 2026-12-09, before any forward signal was logged.** A forward study: no outcome may be read before
**2027-06-01** (and only once at least 30 filled trades across at least 12 distinct Monday-to-Sunday UTC fill weeks
exist). Until then only counts (signals logged, unique coins, date range, majors/confluence counts) are shown. Paper
only; nothing here can authorize real money.

## Why

In `docs/RESULT_CRYPTO_LEVELS_20261208.md` (`crypto-levels`), the registered H2 long pullback rule earned **LEAD** on
unread 2023-06..2024-04 Binance perps (`+5.57 [+0.96, +10.18] R` a week, `t = 2.37`, `+0.24 R` a trade across 1,153
trades, staying positive at `2x` costs). However, 271 of the 273 R came during the November 2023–March 2024 rally, and
stops were wide (median 21% from entry). The short pullback rule already **FAILED** (`t = -0.59`) and is not tested
here.

No unread daily crypto history remains before 2024-06-13, so testing whether the long pullback **LEAD** repeats out of
sample requires a clean forward log.

## Universe and eligibility (strictly point-in-time)

Active Hyperliquid perpetual contracts selected daily via `filter_liquid_universe(..., min_day_vlm_usd=5_000_000,
min_oi_usd=1_000_000, limit=150)`, excluding stablecoin/fiat/gold pegs (`USDC`, `USDT`, `DAI`, `FDUSD`, `USDE`, `TUSD`,
`USDP`, `BUSD`, `PAXG`, `XAUT`) and any `:`-prefixed HIP-3 non-crypto dex contracts.

A coin is eligible at the close of completed UTC day `t` (`signal_day >= 2026-12-09`) when all of the following hold
from completed Hyperliquid `1d` candles strictly through day `t` (`asof_day = t + 1`):

- At least **120 completed daily bars** with finite positive OHLC and close prices.
- All **100 latest consecutive completed UTC days** ending on `t` are present (required by `coin_call.lean`).
- Trailing **30-day mean daily notional volume** (mean of `volume * close` over the last 30 completed daily bars) is at
  least **$5,000,000**.

## Signal rule (`src/crypto_desk/levels.py`, identical to H2 long)

Evaluated once per completed UTC day `t` using bars strictly before `asof_day = t + 1`:

- **Long lean:** `coin_call.lean(close[-100:]).side == "long"` (28-day return positive and day `t` close above its
  100-day simple moving average).
- **Leg:** `levels.find_leg(bars, "long", atr_=atr, asof_day=asof_day)`:
  - `ATR` = mean true range of the last 14 completed days.
  - Leg high `H` = highest high of the last 20 completed days, set no more than 9 days ago (`extreme_day >= t - 9`;
    ties broken to the most recent day).
  - Leg low `L` = lowest low from 20 days before `extreme_day` through `extreme_day`.
  - Requires `H - L >= 3 * ATR`.
- **Entry, stop, target:**
  - Buy limit entry `E = H - 0.5 * (H - L)`. Requires day `t` close `> E` (`pullback_state == "waiting"`).
  - Stop `S = L - 0.25 * ATR`.
  - Target `T = H`.
- **Forward logging (`src/crypto_desk/pullback_forward.py`, nightly via `OptionsDesk_CryptoCrowdingDaily`):**
  - Appends one immutable JSONL record per unique `(coin, "long", extreme_day)` on its first eligible `signal_day` into
    `data/crypto_pullback_forward_log.jsonl`.
  - Stores only point-in-time inputs frozen at signal time (`coin`, `signal_day`, `signal_date`, `side`, `origin_day`,
    `extreme_day`, `origin`, `extreme`, `entry`, `stop`, `target`, `atr`, `close_t`, `stop_frac`, `height_atr`,
    `adv30_usd`, `day_ntl_vlm`, `confluence`, `is_major`, `btc_above_sma100`, `logged_at`).
  - `record()` never evaluates future bars or trade outcomes.

## Execution, costs and R calculation (at read time only, `>= 2027-06-01`)

`pullback_forward.read()` strictly raises `ReadLocked` before `2027-06-01`. On or after the read date, it replays the
logged signals in chronological order per coin using Hyperliquid completed `1d` bars and `1h` funding history, matching
`src/crypto_desk/levels_study.py` verbatim:

- **One live order or position per coin:** a coin with an unfilled order ignores new signals until after day `t + 3`; a
  coin with an open position ignores new signals until after its exit day.
- **Fill:** buy limit at `E`, live for completed UTC days `t + 1` through `t + 3`. Fills on the first day whose low is
  strictly below `E`, at `min(E, open)`.
- **Exits:**
  - On the fill day only the stop can trigger (`low <= S` exits at `min(S, open)`).
  - On days `f + 1` through `f + 7`, checked in order: `open <= S` exits at `open`; `low <= S` exits at `S`;
    `open >= T` exits at `open`; `high >= T` exits at `T`.
  - Otherwise exits at the close of day `f + 7`. A missing bar exits at the last available close.
  - Signals whose 3-day order window + 7-day hold window have not yet completed by the read date are left unresolved
    and excluded from the tally.
- **Costs:** per side `6 bps` if `adv30_usd >= $100M`, `10 bps` if `>= $20M`, else `20 bps`; a stop exit adds `25 bps`.
  Actual Hyperliquid hourly funding prints in `(fill_day 00:00 UTC, exit]` (`00:00` for open exits, `12:00` for intraday
  stop/target exits, `24:00` for close exits) are charged or credited on entry notional. The `2x` cost stress doubles
  trading costs, not funding.
- **Trade R:** `(gross_bps - cost_bps + funding_bps) / stop_bps`, where `stop_bps = (fill_px - S) / fill_px * 10,000`.

## Primary statistic, decision rule and MDE

- **Statistic:** sum of trade `R` per Monday-to-Sunday UTC fill week across every week from the first logged signal
  week through the last fill week (weeks with zero fills count as `0.0`). `t = mean / (sd / sqrt(weeks))`.
- **Minimum sample:** at least **30 filled trades** across at least **12 distinct fill weeks with at least one fill**.
  If unmet on `2027-06-01`, `read()` reports `WAITING_SAMPLE` (counts only, no PnL summary) and the read moves to the
  first day of the first month in which both hold.
- **Decision rule (single primary arm):**
  - **PASS (VALIDATED):** weekly mean `R > 0` at both `1x` and `2x` trading costs, and `t >= 2.00`.
  - **CLOSED (FAILED):** otherwise.
- **Power / MDE:** From `crypto-levels` (`+5.57 [+0.96, +10.18] R/week` over 47 weeks), `min_detectable_effect` is
  `±6.59 R/week` at 80% power. Over ~24 forward weeks (`2026-12-09` to `2027-05-31`), SE scales by `sqrt(47/24) ≈ 1.40`
  (MDE roughly `±9.2 R/week`). If market conditions are flat or bearish and fewer than 30 filled trades or 12 fill weeks
  accumulate by `2027-06-01`, the minimum-sample gate automatically extends collection until powered.
- **Reported secondary diagnostics (cannot change the reading):**
  - `BTC`, `ETH`, and `SOL` majors subset.
  - Entry confluence subset (`entry` within `0.5 ATR` of a swing or period level formed before `origin_day`).
  - Ex-outliers sum (dropping the best 5% of trades).
  - Median stop width and BTC regime split (`btc_above_sma100` True vs. False at signal time).

## Effect on the desk

Until read, the Levels screen keeps the long pullback plan at **LEAD** (may use the profile's risk per trade; never
auto-placed or ranked). **PASS** promotes the daily long pullback plan to **VALIDATED** (paper only). **CLOSED** caps
its risk at `0.5%`, matching any rule without a replicated edge.

**Estimator:** `src/crypto_desk/pullback_forward.py` (`python -m src.crypto_desk.pullback_forward [counts|record|read]`).
**Result:** `docs/RESULT_CRYPTO_PULLBACK_FORWARD_20270601.md`.

## Amendment 2026-12-16: sequential reads

`crypto-pullback-forward`: read every two weeks under its pass bar from 2026-12-16. See `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`. The text above is left as registered.
