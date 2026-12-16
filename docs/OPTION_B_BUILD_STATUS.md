# Option B — Crypto & Leverage Desk: build status

**Last updated:** 2026-11-30 (stock-perp carry and ETH studies)
**Branch:** `feat/option-b-crypto-desk` merged to `main` as PR #172 on 2026-11-30. The coin call is merged as PR #173.
The two studies below are on `feat/crypto-carry-and-eth-studies` (not pushed).
**User guide:** `docs/CRYPTO_DESK.md` · **Result:** `docs/RESULT_CRYPTO_PLAYBOOKS_20261129.md`

## Done

- Phases 1–5 (data, pricing, scanners, staging, paper book, wallet, web, TUI, CLI, alerts).
- **Registered walk-forward: run once on 2026-11-30.** Momentum, washout and squeeze DEAD. Carry SPECULATIVE (+20 bps if
  every order fills passively, -30 bps crossed). The grid is spent (see the ledger).
- Pre-run data audit: strict Bybit OI download, PURR imposter excluded, PUMP/JELLY/LAYER symbols (registration note).
- "What is clear to trade" view: longs, shorts and no trade, ranked by tier then EV per dollar risked
  (`src/crypto_desk/ideas.py`; CLI, TUI and web Desk tab). Checked live in headless Edge.
- Tests: 351 pass in `tests/crypto_desk`. Full suite on Windows, 2026-11-30: branch `0dc5ac8` 371 failed, `main` 371 failed,
  none in the crypto tests. Three tests differ each way. The three that failed only on the branch pass on a rerun. One of
  them, the theme test, fails on `main` too when a saved `settings.json` theme is present, because `test_strategies_menu`
  leaves it set. After `0dc5ac8` only the web page and docs changed; the crypto tests were rerun and pass. mypy: the same
  five Windows-only errors, none in the crypto files. CI (Linux, 3.11 and 3.12, and mypy) passed on `126b2d1`. Coin call: 390 crypto tests pass.

## Remaining

1. Done 2026-11-30: the four new rules were registered, run once and FAILED (`docs/RESULT_CRYPTO_IDEAS_20261130.md`;
   `opt crypto validate-ideas`; holdout unread). The high-risk section is built (`src/crypto_desk/high_risk.py`,
   `opt crypto high-risk`, TUI and web Desk tab): $100 stake, 3 open, paper only, own book, directions unproven.
   Review done 2026-11-30: seven high-risk defects fixed (`0dc5ac8`), the rail and guides finished (`e7875e8`), and the
   open and close flow checked in headless Edge on copies of the databases. The idea study has a recorded funding-stamp
   limitation (see its result).
2. Token-unlock short: feasibility checked, not registered (`docs/FEASIBILITY_TOKEN_UNLOCKS_20261130.md`). The user wants
   a paper desk for now.
   Stock-perp carry: registered, run once and FAILED (`docs/RESULT_STOCK_PERP_CARRY_20261130.md`; nothing built). ETH 2016 to
   2019 coin-call test: passed narrowly (`docs/RESULT_CRYPTO_ETH_TREND_20261130.md`), ETH longs risk 1%, shorts stay at 0.5%.
   Coin call built 2026-11-30 (`src/crypto_desk/coin_call.py`, `opt crypto call`, web): registered Bitcoin 2014 to 2019 test
   passed (t 2.58, timing p 0.020), longs only (`docs/RESULT_CRYPTO_BTC_TREND_20261130.md`). Forward log locked to 2027-06-01 (was 2028-01-03).
3. Decided 2026-11-30: the user does not want the recorder task (`scripts/install_crypto_task.ps1`), because their PC cannot
   stay on. The shadow book and the weekly call log therefore grow only when the desk is opened. For the call log that is
   Monday UTC: Sunday 7 pm to Monday 7 pm Eastern (8 pm to 8 pm in summer). Missed weeks stay missing; never backfill them.
4. Known minors (paper only): the carry ticket does not apply the gross exposure cap, and can leave the spot leg on a
   non-lot size. A market-order desk ticket is not checked against the 15-minute bar it opens in (high-risk
   bets are); changing it would also touch the engine the registered shadow book uses.

## Rules that still hold

- Shadow-book results are locked until 2027-06-01; counts only.
- Do not re-run or tune the four playbooks on the spent grid. Inverting them is also a new question.
