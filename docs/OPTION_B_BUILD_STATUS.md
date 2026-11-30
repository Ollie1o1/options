# Option B — Crypto & Leverage Desk: build status

**Last updated:** 2026-11-30 10:55 EST
**Branch:** `feat/option-b-crypto-desk` (not merged, not pushed)
**User guide:** `docs/CRYPTO_DESK.md` · **Result:** `docs/RESULT_CRYPTO_PLAYBOOKS_20261129.md`

## Done

- Phases 1–5 (data, pricing, scanners, staging, paper book, wallet, web, TUI, CLI, alerts).
- **Registered walk-forward: run once on 2026-11-30.** Momentum, washout and squeeze DEAD. Carry SPECULATIVE (+20 bps if
  every order fills passively, -30 bps crossed). The grid is spent (see the ledger).
- Pre-run data audit: strict Bybit OI download, PURR imposter excluded, PUMP/JELLY/LAYER symbols (registration note).
- "What is clear to trade" view: longs, shorts and no trade, ranked by tier then EV per dollar risked
  (`src/crypto_desk/ideas.py`; CLI, TUI and web Desk tab). Checked live in headless Edge.
- Tests: 343 pass in `tests/crypto_desk` (297 before the high-risk section). Full suite in two worktrees before the view was added: `main` 316 failures, branch
  318. The two extra were the TUI settle timeout under load (fixed) and `test_bull_put_watch`, which also fails on `main`
  after the first run of a day because it writes `C:\dev\null`. Both lists are otherwise identical. mypy: the same 5
  Windows-only errors on both.

## Remaining

1. Done 2026-11-30: the four new rules were registered, run once and FAILED (`docs/RESULT_CRYPTO_IDEAS_20261130.md`;
   `opt crypto validate-ideas`; holdout unread). The high-risk section is built (`src/crypto_desk/high_risk.py`,
   `opt crypto high-risk`, TUI and web Desk tab): $100 stake, 3 open, paper only, own book, directions unproven.
   Not yet done: full repo suite on the final commit, a final review of the high-risk and idea-study code, the guide
   (`docs/CRYPTO_DESK.md`, `docs/COMMANDS.md`) entries for both, and a web check after the panel moved below Conditions.
2. Ask the user about merging, pushing for CI (Python 3.11 / Linux has not run), and installing
   `scripts/install_crypto_task.ps1`.
3. Known minors (paper only): the carry ticket does not apply the gross exposure cap, and can leave the spot leg on a
   non-lot size.

## Rules that still hold

- Shadow-book results are locked until 2027-06-01; counts only.
- Do not re-run or tune the four playbooks on the spent grid. Inverting them is also a new question.
