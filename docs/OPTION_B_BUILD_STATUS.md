# Option B — Crypto & Leverage Desk: build status

**Last updated:** 2026-11-30 10:45 EST
**Branch:** `feat/option-b-crypto-desk` (not merged, not pushed)
**User guide:** `docs/CRYPTO_DESK.md` · **Result:** `docs/RESULT_CRYPTO_PLAYBOOKS_20261129.md`

## Done

- Phases 1–5 (data, pricing, scanners, staging, paper book, wallet, web, TUI, CLI, alerts).
- **Registered walk-forward: run once on 2026-11-30.** Momentum, washout and squeeze DEAD. Carry SPECULATIVE (+20 bps if
  every order fills passively, -30 bps crossed). The grid is spent (see the ledger).
- Pre-run data audit: strict Bybit OI download, PURR imposter excluded, PUMP/JELLY/LAYER symbols (registration note).
- "What is clear to trade" view: longs, shorts and no trade, ranked by tier then EV per dollar risked
  (`src/crypto_desk/ideas.py`; CLI, TUI and web Desk tab). Checked live in headless Edge.
- Tests: 297 pass in `tests/crypto_desk`. Full suite in two worktrees before the view was added: `main` 316 failures, branch
  318. The two extra were the TUI settle timeout under load (fixed) and `test_bull_put_watch`, which also fails on `main`
  after the first run of a day because it writes `C:\dev\null`. Both lists are otherwise identical. mypy: the same 5
  Windows-only errors on both.

## Remaining

1. Design for the two requests of 2026-11-30: (a) backtest new long/short ideas on unspent data, (b) a high-risk section.
   Neither is started; the design was put to the user.
   - Fresh data found: the Binance public archive (data.binance.vision) has 923 USDT perps with daily and intraday candles
     and funding from 2020 (delisted coins included, e.g. LUNA) and open interest from 2020-09. Use dates before
     2024-06-13 only, preregister first, and hold out a final slice.
2. Ask the user about merging, pushing for CI (Python 3.11 / Linux has not run), and installing
   `scripts/install_crypto_task.ps1`.
3. Known minors (paper only): the carry ticket does not apply the gross exposure cap, and can leave the spot leg on a
   non-lot size.

## Rules that still hold

- Shadow-book results are locked until 2027-06-01; counts only.
- Do not re-run or tune the four playbooks on the spent grid. Inverting them is also a new question.
