# Option B — High-Risk Crypto & Leverage Desk Build Status

**Last updated:** 2026-11-29 22:31 EST  
**Branch:** `main`  
**Ring-fenced package:** `src/crypto_desk/` (zero Option A regressions; `src/core/sizing.py`, `src/leverage_selector.py`, `src/leverage/paper.py`, `paper_trades_crypto.db`, and `paper_trades_leverage.db` untouched).

---

## Snapshot Right Now (Safe Pause Point)
- **Phases 1, 2 (incl. live-audit hardening), and 3 code & unit tests are ALL written, passing (`70/70` in `tests/crypto_desk/`), and `mypy`-clean (`0` issues across all 10 `src/crypto_desk/` files).**
- All background subagents have been stopped cleanly so no extra usage is being consumed.
- **Exact next step on resume:**
  1. Run a 15-second **live smoke test & adversarial audit** on Phase 2's hardened `pred_bridge.py` and Phase 3's `scanners.py` + `validation.py` against real Hyperliquid candles/funding/perps/spots to verify confidence in the actual live leverage suggestions and walk-forward numbers.
  2. Fix anything turned up by that live audit (if any).
  3. Build **Phase 4** (`staging.py`, `paper_book.py`, `wallet.py`) → test + commit checkpoint.
  4. Build **Phase 5** (`alerts.py`, `web.py`, topbar `[A] TFSA ⇄ [B] CRYPTO` switcher in `src/web_terminal.py` & `src/api.py`, dedicated ring-fenced TUI app `opt crypto tui`, CLI `opt crypto` / `opt notify --crypto`) → full Option A + B verification + live local server probe + final commit.

---

## Approved Architectural Decisions
1. **Historical OI for Phase 3 backtests**: Support optional `COINALYZE_API_KEY`, include zero-key **Bybit public historical OI** (`/v5/market/open-interest`) proxy fallback, and accumulate native Hyperliquid `oi_snapshots` on every live scan.
2. **TUI Option B layout (Phase 5)**: Dedicated ring-fenced Textual app (`opt crypto tui` / `opt desk --crypto`) with crimson/amber palette so Option A TFSA tabs/keys stay isolated.
3. **Existing `src/leverage/paper.py`**: Left untouched (strict Option B ring-fencing); all new Option B SQLite helpers use `contextlib.closing(sqlite3.connect(...))` to prevent Windows file-lock errors.
4. **Honesty & Confidence Standard**: Every pricing formula, live feed parser, probability model, scanner, and walk-forward backtest is verified with BOTH offline adversarial tests AND live production API checks. Backtest-only edges carry permanent `SURVIVORSHIP_CAVEAT` (capped at `LEAD` until forward paper validation).

---

## Phase-by-Phase Progress

### ✅ Phase 1 — Data & Pricing Core (`COMPLETE & LIVE-VERIFIED`, committed in `c88618d`)
- `src/crypto_desk/__init__.py`, `profile.py`, `db.py`, `hyperliquid.py`, `feeds.py`, `pricing.py`
- `src/crypto/data_fetching.py` (Deribit `08:00 UTC` expiry + `underlying_index`)
- `.env.example` (`COINALYZE_API_KEY`, `COINGECKO_API_KEY`, `HELIUS_API_KEY`)
- Live-verified: Hyperliquid `179` perps, `7` tiered margin tables, `359` spot pairs, `235` predicted-funding coins, `kBONK`/`UBONK` `1000.0x` multiplier (`-19.2 bps` real basis), Kraken `PF_XBTUSD` linear funding (`3.72% APR`), Deribit BTC DVOL (`53.93%`) & 952-row chain, Bybit 4h OI, Alternative.me F&G.

### ✅ Phase 2 — Prediction Markets × Deribit RND Bridge + Vehicle Switcher (`COMPLETE & HARDENED`)
- `src/predmarkets/kalshi.py` (`CRYPTO_SERIES`, optional strike/prior/rule metadata, strict `<= 0.05` `prev_mid()` & `shift_24h()`).
- `src/probability_lab/rnd.py` (optional `lo`/`hi` bounds on `rnd_from_smile()`).
- `src/crypto_desk/pred_bridge.py` + `tests/crypto_desk/test_pred_bridge.py`:
  - Implemented & updated with the 3 live-audit hardening fixes (exclude `< 0.5d` expiring Deribit slices, gate `actionable=False` on `< 6h` / deep `EXTRAPOLATED_SHORT` / `MODEL_DISAGREEMENT` `> 3 pts`, and scope `CALENDAR_ARB_WARN` to realistic moneyness & actual bracketing slices).
  - *Resume check*: Re-run live smoke test on hardened `pred_bridge.py` + `vehicle.py` (`select_deribit_option_for_view` + `compare_perp_vs_option`).
- `src/crypto_desk/vehicle.py` + `tests/crypto_desk/test_vehicle.py` (`1.0` multiplier, `365d`, signed HL funding, exact tiered HL liq + `3x` guard, `IV/RV` thresholds + `BINARY_CATALYST_RISK` override).

### 🟡 Phase 3 — Alpha Scanners & Walk-Forward Validation (`CODE & OFFLINE TESTS COMPLETE; LIVE NUMBER AUDIT PENDING`)
- **Files built & passing offline (`70 passed` across `tests/crypto_desk/`, `mypy` 0 issues across 10 `src/crypto_desk/` files):**
  - `src/crypto_desk/scanners.py` — 50–150 coin scanners: Vol-Managed X-Sect Momentum (+ funding/OI crowding throttle + Fri–Sun weekend flag), Delta-Neutral Funding Carry & Spot-Perp Basis Harvester (`HL_NATIVE_SPOT` vs `CROSS_VENUE_SPOT`), OI Washout Reversal, Negative-Funding Short Squeeze.
  - `src/crypto_desk/validation.py` — purged/embargoed rolling walk-forward OOS backtester net of HL Maker ALO & Taker fees, slippage proxy, and hourly funding accrual; `2x` stress test; `SURVIVORSHIP_CAVEAT`; `validation_scoreboard` persistence in `db.py`.
  - `tests/crypto_desk/test_scanners.py`, `tests/crypto_desk/test_validation.py`.
- **Remaining before marking Phase 3 100% locked:**
  - Deep code review + adversarial numerical audit of `scanners.py` & `validation.py` (the Phase 3 subagent finished writing code & passing tests, and was paused before its final adversarial review pass to save usage).
  - Run live smoke test of all 4 scanners + walk-forward validator against live Hyperliquid data (candles, funding history, `metaAndAssetCtxs`, `spotMetaAndAssetCtxs`, `predictedFundings`, `l2Book`) to confirm realistic, trustworthy leverage suggestions & net-of-cost metrics.

### ⏳ Phase 4 — Crypto Staging, Paper Perp Book & Live Read-Only HL Wallet (`PENDING`)
- `src/crypto_desk/staging.py` — Leverage Shout ticket builder (`gates`, Maker ALO limit ladder, Net EV, Breakeven Hours, `3x` liq guard / `LIQ_TRAP`).
- `src/crypto_desk/paper_book.py` — ring-fenced `data/crypto_paper.db` (SQLite WAL + `contextlib.closing()`, hourly funding accrual, stop/liq triggers, post-mortem close tags, CSV tax export).
- `src/crypto_desk/wallet.py` — read-only Hyperliquid `0x` monitor (positions, margin ratio, live liq distance, cumulative funding) + optional Helius Solana spot collateral balance reader.
- Unit tests (`tests/crypto_desk/test_staging.py`, `test_paper_book.py`, `test_wallet.py`) + live read-only check + commit checkpoint.

### ⏳ Phase 5 — Bloomberg CRT Option B Web Cockpit + TUI/CLI + Alerts + Final Verification (`PENDING`)
- `src/crypto_desk/alerts.py` — high-conviction squeeze/washout/carry + live HL liq-proximity alerts wired into `src/notifications.py` (`opt notify --crypto`, Discord embeds + Windows Toasts).
- `src/crypto_desk/web.py` — crimson/amber 5-tab CRT UI (`/crypto`, own `localStorage['crypto-desk-theme']`) + `/crypto/api/*` endpoints wired into BOTH `src/web_terminal.py` (`serve_web_terminal` + topbar `[A] TFSA ⇄ [B] CRYPTO` switcher) and `src/api.py`.
- Dedicated ring-fenced Option B Textual TUI (`opt crypto tui` / `opt desk --crypto`) + CLI commands (`opt crypto ...`) in `src/cli/main.py` & `src/cli/notify.py`.
- Full offline tests (Option A + Option B) + `mypy --config-file mypy.ini --platform linux src/` clean + live local HTTP probe of `/desk` and `/crypto` + final commit.

---

## Copy-Paste Prompt to Resume in a New Session
```text
Read docs/OPTION_B_BUILD_STATUS.md and git log -n 5 --stat in C:\Users\Oliver\desktop\options.
Continue building Option B from the exact pause point:
1. Perform a quick adversarial review + live Hyperliquid/Deribit/Kalshi/Polymarket smoke test on the hardened Phase 2 (pred_bridge.py, vehicle.py) and newly written Phase 3 (scanners.py, validation.py) so we are 100% confident in the live numbers and leverage recommendations; fix any issues found and commit.
2. Execute Phase 4 (staging.py, paper_book.py, wallet.py + tests + mypy + commit checkpoint).
3. Execute Phase 5 (alerts.py, web.py, /crypto + [A] TFSA <-> [B] CRYPTO switcher in src/web_terminal.py & src/api.py, dedicated ring-fenced Option B TUI, CLI hooks, full tests + mypy + live local server check + final commit).
Update docs/OPTION_B_BUILD_STATUS.md and commit after every phase.
```
