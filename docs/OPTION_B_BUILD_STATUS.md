# Option B — High-Risk Crypto & Leverage Desk Build Status

**Last updated:** 2026-11-29 21:50 EST  
**Branch:** `main`  
**Ring-fenced package:** `src/crypto_desk/` (zero Option A regressions; `src/core/sizing.py`, `src/leverage_selector.py`, `src/leverage/paper.py`, `paper_trades_crypto.db`, and `paper_trades_leverage.db` untouched).

---

## Approved Architectural Decisions
1. **Historical OI for Phase 3 backtests**: Support optional `COINALYZE_API_KEY`, include zero-key **Bybit public historical OI** (`/v5/market/open-interest`) proxy fallback, and accumulate native Hyperliquid `oi_snapshots` on every live scan.
2. **TUI Option B layout (Phase 5)**: Dedicated ring-fenced Textual app (`opt crypto tui` / `opt desk --crypto`) with crimson/amber palette so Option A TFSA tabs/keys stay isolated.
3. **Existing `src/leverage/paper.py`**: Left untouched (strict Option B ring-fencing); all new Option B SQLite helpers use `contextlib.closing(sqlite3.connect(...))` to prevent Windows file-lock errors.
4. **Honesty & Confidence Standard**: Every pricing formula, live feed parser, and probability model is verified both with offline adversarial unit tests AND live production API smoke tests before advancing phases. Backtest-only edges carry permanent `SURVIVORSHIP_CAVEAT` (capped at `LEAD` until forward paper validation).

---

## Phase-by-Phase Progress

### ✅ Phase 1 — Data & Pricing Core (`COMPLETE & LIVE-VERIFIED`)
- **Files built / updated:**
  - `src/crypto_desk/__init__.py`
  - `src/crypto_desk/profile.py` — ring-fenced `data/crypto_profile.json`, atomic writes, read-only public `0x` / Base58 Solana address validation, recursive secret-key guard (rejects hex keys, mnemonics, byte arrays, Base58 64-byte Solana keypairs).
  - `src/crypto_desk/db.py` — `data/crypto_market.db` SQLite WAL with `contextlib.closing()`, `kv_cache`, `perp_candles`, `funding_history`, `oi_snapshots`, `validation_scoreboard`, case-preserving `k`-prefixed coin keys (`kPEPE`, `kBONK`).
  - `src/crypto_desk/hyperliquid.py` — zero-key `POST https://api.hyperliquid.xyz/info`, thread-safe `<= 900 wt/min` token-bucket limiter (base + item-weight surcharges), `metaAndAssetCtxs` (`maxLeverage`, `marginTables`), `spotMetaAndAssetCtxs` (`@index`, Unit aliases `UBTC->BTC`, `UETH->ETH`, `USOL->SOL`, `UBONK->kBONK`, plus `perp_to_spot_multiplier` / `spot_px_for_perp` 1000× scaling fix for `k`-prefixed perps), interval-normalized `predictedFundings`, 500-row paginated `fundingHistory` & `userFunding`, 5,000-bar paginated `candleSnapshot`, `l2Book`, read-only `clearinghouseState` / `spotClearinghouseState`.
  - `src/crypto_desk/feeds.py` — Deribit cached DVOL + chain snapshot wrapper, Kraken Futures public tickers (fixed `PF_` linear `raw_fr / ref_px` vs `PI_` inverse `raw_fr * ref_px` funding scaling + `±0.25%/hr` cap), DefiLlama stablecoins (`get_aggregated_stablecoin_flow`), Alternative.me Fear & Greed, zero-key Bybit historical OI proxy, optional keyed Coinalyze / CoinGecko / Helius adapters.
  - `src/crypto_desk/pricing.py` — Perp Tier 0 (`1.5/4.5 bps`) & Spot Tier 0 (`4.0/7.0 bps`) + DEX swap leg fees; real L2 VWAP slippage at `$2k/$10k/$25k/$50k` + `ILLIQUID_BOOK` stop-depth gate; exact 1h HL funding formula (`0.01%/8h`, `±0.05%` clamp, `±0.5%/hr` cap); exact rational piecewise-linear HL isolated liquidation price with per-asset tiered `MMR` & deductions; asymmetric `max_safe_leverage` (`3.0x` stop-to-liq buffer) + `LIQ_TRAP` vs `EXCEEDS_USER_LEVERAGE_CAP`; vol-targeted ATR sizing (smooth `1.0x–2.0x` on volatile alts); Maker ALO vs Taker Net EV; exact Carry Breakeven Hold Hours (symmetric negative-basis drag + short-leg liquidation safety).
  - `src/crypto/data_fetching.py` — fixed Deribit expiry hour to `08:00 UTC`, preserved `underlying_index` / `expiration_timestamp_ms`.
  - `.env.example` — documented optional `COINALYZE_API_KEY`, `COINGECKO_API_KEY`, `HELIUS_API_KEY`.
- **Live smoke-test verification:**
  - Hyperliquid live: `179` perps, `7` tiered margin tables, `359` spot pairs, `235` predicted-funding coins, BTC L2 `0.17 bps` spread / `$6.46M` bid depth, `kBONK` perp vs `UBONK/USDC` spot verified at `1000.0x` multiplier (`-19.2 bps` real basis instead of `+99,900%`).
  - Kraken Futures live: `195` tickers, `PF_XBTUSD` verified at `3.72% APR` (confirming linear `raw_fr / ref_px` fix).
  - Deribit live: BTC DVOL `53.93%` (`91.8%` 1y pct), BTC options chain `952` rows (`08:00 UTC`).
  - Bybit live: BTC 4h OI `18` rows (3d). Alternative.me F&G: `19` (Extreme Fear).

### ✅ Phase 2 — Prediction Markets × Deribit RND Bridge + Vehicle Switcher (`COMPLETE; 3 live-audit hardening tweaks queued into Phase 3`)
- **Files built / updated:**
  - `src/predmarkets/kalshi.py` — backwards-compatible `CRYPTO_SERIES` (`KXBTC`, `KXBTCD`, `KXBTCMAXY`, `KXBTCMINY`, `KXETH`, `KXETHD`, `KXSOL`, `KXSOLD`), optional strike/prior/rule metadata on `Quote`, strict `<= 0.05` `prev_mid()` & `shift_24h()`.
  - `src/probability_lab/rnd.py` — optional `lo`/`hi` bounds on `rnd_from_smile()` (bit-identical defaults for Option A).
  - `src/crypto_desk/pred_bridge.py` — Deribit OTM-only Black-76 SVI surface (`P_Q(S_T > K) = -dC_fwd/dK`), `±5σ` RND cross-check, total-variance $w(k, T)$ time interpolation, exact GBM log-drift one-touch barrier math ($m = -0.5\sigma^2$, multiplier $S/H$, tagged `BARRIER_APPROX` at `>= 10 pts`), Kalshi crypto+macro & Polymarket targeted Gamma+CLOB fetchers (`<= 5pt` spread guard), Macro Catalyst Throttle (`DEPLOY` / `HALF_SIZE` / `HEDGED_ONLY`).
  - `src/crypto_desk/vehicle.py` — crypto-native Hyperliquid Perp vs Deribit Option risk-matched switcher (`1.0` multiplier, `365d`, signed HL funding, exact tiered HL liq + `3x` guard, `IV/RV > 1.20` RICH → Perp vs `IV/RV < 0.90` or `BINARY_CATALYST_RISK` → Option).
- **Verified offline tests & typechecks:**
  - `.venv\Scripts\python.exe -m pytest -p no:cacheprovider tests/crypto_desk/ tests/predmarkets/ tests/test_probability_rnd.py tests/test_leverage_selector.py -q` → **107 passed**.
  - `.venv\Scripts\python.exe -m mypy --config-file mypy.ini --platform linux src/crypto_desk/ src/predmarkets/kalshi.py src/probability_lab/rnd.py src/crypto/data_fetching.py` → **0 issues (11 files)**.
- **Live smoke-test catches being hardened in Phase 3 round:**
  1. Exclude `< 0.5d` expiring Deribit slices (e.g. `0.2d` with stale `27.1%` IV vs `49.9%` on `1.2d`) when longer slices exist.
  2. Never mark `actionable=True` when `dte_days < 0.25` (6h), when `EXTRAPOLATED_SHORT` extrapolates below `0.5 * shortest_slice_T`, or when `|p_exact - p_rnd_crosscheck| > 3.0 pts` (`MODEL_DISAGREEMENT`).
  3. Scope `calendar_arbitrage` check to realistic moneyness (not `k = ±1.0` / 25-sigma wings on 2d expiries) and attach `CALENDAR_ARB_WARN` only when the contract's actual bracketing slices violate monotonicity near its strike.

### 🔄 Phase 3 — Alpha Scanners & Walk-Forward Validation (`IN PROGRESS`)
- **Files to build:**
  - `src/crypto_desk/scanners.py` — 50–150 liquid HL perp scanners (`dayNtlVlm >= $10M`, `OI >= $5M`):
    1. Vol-Managed Cross-Sectional Momentum (`3d/7d/14d/30d` return/`RV_20`, RS vs BTC, BTC regime gating, Funding/OI crowding size throttle + tighter ATR stop, Weekend Fri 21:00–Sun 21:00 UTC overlay).
    2. Delta-Neutral Funding Carry & Spot-Perp Basis Harvester (`HL_NATIVE_SPOT` vs `CROSS_VENUE_SPOT`, `spot_px_for_perp` scaling, breakeven hours, 7d stability, HL vs CEX spread, auto-exit `< 4.5%` / negative).
    3. OI Washout & Forced-Liquidation Cascade Reversal (`dOI <= -10%` 4h–24h + liq/wick exhaustion + funding reset `<= 0` + structure reclaim).
    4. Negative-Funding Short Squeeze (`price > 20d/50d EMA`, RS vs BTC, funding `< -20% APR`, rising OI confirmation vs explicit proxy tag).
  - `src/crypto_desk/validation.py` — purged/embargoed rolling walk-forward OOS backtester net of Maker ALO & Taker fees, slippage proxy, and **actual hourly funding accrual**; `2x` stress test; point-in-time rolling 14d dollar-volume filter; `SURVIVORSHIP_CAVEAT` (caps backtest-only at `LEAD`); persists to `validation_scoreboard`.
  - `tests/crypto_desk/test_scanners.py`, `tests/crypto_desk/test_validation.py`, + Phase 2 hardening regression tests.
- **After Phase 3:** Run live walk-forward & live scanner smoke test on real Hyperliquid 4h/1d candles & funding history, audit numbers, then commit Phase 3 checkpoint!

### ⏳ Phase 4 — Crypto Staging, Paper Perp Book & Live Read-Only HL Wallet (`PENDING`)
- `src/crypto_desk/staging.py` — Leverage Shout ticket builder (`gates`, Maker ALO limit ladder, Net EV, Breakeven Hours, `3x` liq safety / `LIQ_TRAP`).
- `src/crypto_desk/paper_book.py` — ring-fenced `data/crypto_paper.db` (hourly funding accrual, stop/liq triggers, post-mortem close tags, CSV tax export).
- `src/crypto_desk/wallet.py` — read-only Hyperliquid `0x` monitor (positions, margin ratio, live liq distance, cumulative funding) + optional Helius Solana spot collateral balance reader.
- Unit tests + commit Phase 4 checkpoint.

### ⏳ Phase 5 — Bloomberg CRT Option B Web Cockpit + TUI/CLI + Alerts + Full Verification (`PENDING`)
- `src/crypto_desk/alerts.py` — high-conviction squeeze/washout/carry + live HL liq-proximity detector wired into `src/notifications.py` (`opt notify --crypto`, Discord embeds + Windows Toasts).
- `src/crypto_desk/web.py` — crimson/amber 5-tab CRT HTML (`/crypto`, own `localStorage['crypto-desk-theme']`) + `/crypto/api/*` handlers wired into BOTH `src/web_terminal.py` (`serve_web_terminal` + topbar `[A] TFSA ⇄ [B] CRYPTO` switcher) and `src/api.py`.
- Dedicated ring-fenced Option B TUI (`opt crypto tui` / `opt desk --crypto`) + CLI commands (`opt crypto ...`) in `src/cli/main.py` & `src/cli/notify.py`.
- Full offline unit tests + Option A regression tests + `mypy --config-file mypy.ini --platform linux src/` clean + live local server check + final commit.

---

## How to Resume in a Fresh Session
If usage resets mid-build, start a new session with:
> "Read `docs/OPTION_B_BUILD_STATUS.md` and `git log -n 5 --stat`, verify the current tests/mypy, and continue Option B from the next unfinished phase."
