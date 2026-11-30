# Option B — Crypto & Leverage Desk: build status

**Last updated:** 2026-11-29 23:45 EST
**Branch:** `feat/option-b-crypto-desk` (not merged, not pushed; `main` is at `90957d4`)
**User guide:** `docs/CRYPTO_DESK.md`

## Where things stand

| Part | State |
|---|---|
| Phases 1–3 (data, pricing, bridge, scanners, walk-forward engine) | Done. Live audit found 15 defects; all fixed with regression tests (`tests/crypto_desk/test_phase3_audit.py`) |
| Phase 4 (`staging.py`, `paper_book.py`, `wallet.py`, `sync.py`) | Done. Wallet funding signs checked on live public vaults |
| Phase 5 (`live.py`, `payload.py`, `alerts.py`, `web.py`, `web_page.py`, `render.py`, `tui.py`, `src/cli/crypto.py`, `opt notify --crypto`) | Done. Driven live in headless Edge (desktop and phone size) and in the TUI |
| Crypto tests | Last complete `tests/crypto_desk` run had 277 pass and 1 failure, a wrong test expectation since corrected; tests added later passed in their own files. **One complete run on the final commit is still owed.** mypy clean |
| Registered walk-forward study | **NOT RUN.** Preregistered in `2aa2a79`. History download interrupted at 59 of 149 coins, about 40% |
| Full-repo suite against `main` | **NOT DONE.** One branch run hit 30 failures outside the crypto tests and stopped at `--maxfail=30`. They resemble the known Windows-only failures, but no comparison with `main` has finished |
| Python 3.11 / Linux CI | Not run (nothing pushed) |

## Remaining steps, in order

1. **Resume the download** (about 90 minutes; resumable, safe to interrupt, computes no return):
   `.venv\Scripts\python.exe -m src.cli.main crypto validate`
   Run it in the background and re-run the same command if it stops on a network error. It re-checks daily candles
   first (a few minutes), then skips everything already stored. It shares Hyperliquid's 1,200/min request limit with
   the desk, so live scans may be slow or fail while it runs.
2. **Run the full test suite on the branch and on `main`** in two worktrees with `PYTHONUTF8=1`, and list failures that
   exist only on the branch. Use `--basetemp` (the default pytest temp folder is not readable on this PC).
3. **Run the registered estimator once**, only after step 1 finishes:
   `.venv\Scripts\python.exe -m src.cli.main crypto validate --no-backfill --run`
   Parameters may not change after it is read. Disclose in the result that `validation.py` gained one line after the
   preregistration commit (`window_returns` in the stored details, reporting only).
4. Write `docs/RESULT_CRYPTO_PLAYBOOKS_20261129.md`; update the `crypto-playbooks` entry and add the spent data budget in
   `configs/research_ledger.json` (append text by hand; re-dumping the JSON reformats the whole file); then
   `python -m scripts.research_ledger`.
5. Check the cockpit's Signals and Lab tabs with real scoreboard data, then do a final review of `main..HEAD`.
6. Ask the user about merging, pushing for CI, and installing `scripts/install_crypto_task.ps1`. None has been done.

## Decisions made while building (tell the user in the final report)

- Worked on a branch instead of `main`.
- The walk-forward study follows the repo's preregistration rules; a LEAD also needs taker EV > 0 and t ≥ 1.645.
- No macro data means half size (it used to mean "all clear").
- Income from funding is credited with a 24h half-life; funding cost is charged in full.
- Delisted coins are in the sample; carry pays DEX costs unless the coin has a price-matched Hyperliquid spot pair.
- Shadow-book results are locked until 2027-06-01; only counts may be shown.
- Final review is a self-review (no reviewer subagent was requested).

## Evidence already gathered

- Prediction markets against Deribit: 523 contracts compared, mean gap 0.6–1.0 points.
- Backtest engine on random walks: momentum +0.2 bps (se 6.5), squeeze +2.4 bps (se 9.2), so no sign of lookahead
  (`tests/crypto_desk/test_engine_null.py`). The washout playbook was checked on only 248 trades (t −0.78).
- Full scan of 23 coins: 27 s cold, 9 s warm, with all 13 feeds healthy.

## Resume prompt

```text
Read docs/OPTION_B_BUILD_STATUS.md and continue from "Remaining steps". Start the resumable download first
(.venv\Scripts\python.exe -m src.cli.main crypto validate, in the background), then work through the other steps.
Do not run the estimator until the download has finished, and never print shadow-book returns.
```
