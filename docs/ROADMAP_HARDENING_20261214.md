# Implementation Roadmap: Operational Hardening, Calibration Flywheel & UI Modularization

*Generated 2026-12-14 against `main` (`da5bff5`, post PRs #210–#216).*

## Verified Root-Cause Context (2026-12-14 Snapshot)
- **Live Capture Gaps (`src/mission_control.py`, counts & timestamps only)**:
  1. `PEAD_AND_REVISIONS` (`data/estimates_archive.db`, unlocks `2027-01-15`) & `DISCOVER_LENS_FORWARD` (`data/lens_forward.db`, unlocks `2027-05-25`): `estimates_archive` and `topdown.forward_log.run_snapshot()` currently only run inside `src/maintenance.py::run_startup_maintenance` (`logs/.maintenance_state.json` still shows `2026-11-25` for both), not inside the nightly scheduled runner `src/research_capture.py::run()`. `data/cloud_records` (`options-data`) was initialized on `2026-12-14` with `record.yml` + `record_crypto.yml`, but `research_capture.py` never calls `cloud_records.sync_and_import()` and no `estimates/*.db.xz` nights have synced back yet.
  2. `CRYPTO_PULLBACK_FORWARD` (`data/crypto_pullback_forward_log.jsonl`, unlocks `2027-06-01`): `src/research_capture.py::record_crypto_crowding()` only invokes `crowding_forward.record()` and skips `record_levels()` + `pullback_forward.record()`. In addition, `src/crypto_desk/pullback_forward.py::record()` only writes to `data/crypto_pullback_forward_log.jsonl` when `new_rows` is non-empty, so `src/mission_control.py` cannot distinguish *"ran cleanly with 0 signals today"* from *"job stalled"*.
- **Personal Calibration Sample Power**: `data/fills.db` (`O1_FILL_K`, 0/20 fills) and `data/tfsa_profile.json::core_holdings` need low-friction capture/markout workflows wired into the daily ritual.
- **Monolithic UI Files**: `src/web_terminal.py` (4,930 lines), `src/crypto_desk/web_page.py` (3,494 lines), and `src/decision_hub/web_page.py` (2,149 lines).

---

## Baseline & Guardrails
- Repo: this checkout's root (latest `main` includes PRs #210–#216: Chart Reads, Forensics, Replay Gyms, Unified Portfolio, Execution Coach, Weekly Quant Review, Mission Control).
- Read `CLAUDE.md` and `docs/RESEARCH_LEDGER.md` first.
- Hard rules:
  1. Never print/summarize locked forward study returns before their read dates (`2027-01-15` revisions, `2027-03-01` selector, `2027-05-25` lenses, `2027-06-01` crypto/options wave, `2028-01-03` coin calls, `o1-fill-k` < 20 fills) — counts, timestamps, and capture health ONLY.
  2. Never fabricate direction forecasts or fill/interpolate missing quotes. Never compare adjusted `equity_ohlcv.db` closes raw against option strikes. Never mutate/backfill `chain_snapshots`.
  3. Any new probability shown on any screen gets an entry in `configs/probability_labels.json`; any new quantitative claim/model gets preregistered in `configs/research_ledger.json` before reading outcomes.
  4. Shared UI CSS/JS live in `src/web_chrome.py` (must support `dark`, `quant_desk`, `paper` themes, `comfortable`/`compact` density, zero external CDNs, single `<script>` tag per page, and pass `tests/test_web_chrome_consistency.py` and `tests/crypto_desk/test_web.py::test_page_escapes_every_server_string_it_inserts`).
  5. Test with `.venv\Scripts\python.exe -m pytest <paths> -q -p no:cacheprovider --basetemp <writable_dir>` and `.venv\Scripts\python.exe -m mypy src/ --platform linux --config-file mypy.ini`.
  6. `origin/main` has branch protection (3 required CI checks) — work on a feature branch per phase and merge via PR. Run standalone `git` / `gh` commands (avoid chaining multiple commands with `;`) for clean CLI auto-approval.

---

## Phased Build Plan (Execute One Phase per PR)

### Phase 1 (P0 — Before `2027-01-15` Unlock) — Capture-Gap Remediation, Heartbeat Receipts & Cloud-Sync Reliability
Fix all 3 live capture gaps surfaced by `src/mission_control.py` without compromising point-in-time study integrity:
- **Wire Cloud Sync + Missing Nightly Recorders into `src/research_capture.py`**:
  - At the start of `research_capture.py::run()`, invoke failure-isolated `cloud_records.sync_and_import()` so GitHub Actions (`options-data`) nights (`chains`, `estimates`, `crypto`) merge into local DBs before local fallbacks run.
  - Add failure-isolated `record_estimates_archive(day)` fallback in `research_capture.py::run()` (idempotent: only runs `estimates_archive.archive_symbols(...)` when `data/estimates_archive.db` lacks `snap_date = day` after cloud sync).
  - Add failure-isolated `record_lens_forward(day)` in `research_capture.py::run()` right after `refresh_nightly_caches(day)` calling `src/topdown/forward_log.py::run_snapshot(record_date=day, expected_session=day)`.
  - Update `src/topdown/forward_log.py::run_snapshot()` so incomplete-archive diagnostics report the exact lagging ticker(s) and count in the returned receipt (preserving `docs/PREREG_DISCOVER_LENS_FORWARD_20261125.md` point-in-time rules; never fabricate prices).
  - Fix `research_capture.py::record_crypto_crowding()` so it also runs `crowding_forward.record_levels()` and `pullback_forward.record()` (failure-isolated, matching `crowding_forward.py::main("record")` and `src/cloud_crypto.py`).
- **Capture Heartbeats for Sparse/Event-Driven Logs (`CRYPTO_PULLBACK_FORWARD` & Friends)**:
  - Have `src/crypto_desk/pullback_forward.py::record()` write an atomic counts-only heartbeat receipt (e.g. `data/capture_heartbeats.json`, keyed by `study_id`: `{last_run_utc, signal_date, scanned, universe, logged}`) even when `logged == 0`, and have `src/cloud_crypto.py::import_crypto()` carry over the cloud runner's `state/last_crypto_night.json` status/timestamp.
  - Update `src/mission_control.py` to consult `data/capture_heartbeats.json` plus `cloud_records.store_status()` and `cloud_records.crypto_status()`:
    - Distinguish `OK` (rows fresh), `OK_QUIET` (heartbeat fresh within cadence window, `0` new signals fired — e.g. bearish regime for H2 long pullbacks), and `GAP_ALERT` / `MISSING` (no fresh rows AND no fresh heartbeat).
    - Render a compact **Cloud Recorder Health** strip (`options-data` stock/estimates + crypto last-night status) in `/desk` Tab 5 `Mission Lab` (`renderMissionControl`).
- **Verification**:
  - Unit tests covering `research_capture.py` new steps + failure isolation, `pullback_forward` 0-signal heartbeat write, `mission_control` `OK_QUIET` vs `GAP_ALERT` classification, zero-leak canary (zero return/PnL keys), and Node.js UI test for the updated Mission Control panel.
  - Verify `opt lab cloud-sync` / `python -m src.research_capture --check` dry-run cleanly.

### Phase 2 (P1) — Personal Execution & Calibration Data Flywheel
Reduce logging friction so `data/fills.db`, `data/tfsa_profile.json::core_holdings`, and replay/journal logs reach statistically meaningful personal sample sizes:
- **Guided 20-Fill O1 Execution Sprint & 1-Click Post-Fill Markout**:
  - Extend `src/execution_coach.py` + `src/fill_experiment.py` with `list_pending_markouts(min_age_minutes=15)` returning fills in `data/fills.db::real_fills` where `filled = 1` and `mark_after_mid IS NULL`, plus `update_fill_markout(fill_id, mark_after_mid, mark_after_minutes)`.
  - Expose `GET /api/desk/pending_markouts` and `POST /api/desk/fill_markout` in `src/web_terminal.py` (with optional live quote mid lookup from cached chain/yfinance when available, falling back to manual mid input — never fabricating quotes).
  - Add a compact **O1 20-Fill Sprint** bar (`n / 20 fills`, pending markout badge with 1-click markout modal, and quick-log button) inside `/desk` Tab 4 Execution Coach + staging modals, and add an `opt desk log-fill` CLI shortcut that auto-attaches the live H4 timing bucket & Chart Read stance.
- **60-Second Core Holdings Sync & Weekly Mastery Habit Tracker**:
  - Add `POST /api/desk/core_holdings` (or inline editable Core Holdings table alongside the existing Wealthsimple CSV importer `run_desk_import_ws_csv`) in `/desk` Tab 4 so `data/tfsa_profile.json::core_holdings` stays current and powers accurate SPY-beta `Δ$` in `src/portfolio_unified.py`.
  - Extend `src/trader_review.py` + `/decide` Tab 4 `Weekly Review` with a **Mastery Flywheel Progress** strip tracking weekly/cumulative counts toward personal calibration milestones (`20` O1 real fills, `50` blind replay reps across `/crypto` Tab 9 + `/desk` Options Hub Replay, `%` of desk plans/picks with thesis tags).
- **Optional Sunday Quant Digest CLI (`opt review --weekly`)**:
  - Add a read-only CLI command combining `src/trader_review.py` (Process×Outcome 2×2, tilt flags, rule-break cost, Chart Read adherence) and `src/mission_control.py` (capture gap alerts & days to next unlock — strictly ZERO locked forward returns), with an optional `--discord` flag reusing existing webhook utilities.
- **Verification**:
  - Unit tests for pending-markout detection, markout update & adverse-selection sign (`BUY` vs `SELL`), core holdings validation, Mastery Flywheel counts, zero-leak assertions on `opt review --weekly`, and Node.js UI tests for `/desk` & `/decide`.

### Phase 3A (P2) — Modularize `src/web_terminal.py` (~4,930 lines → `src/web_desk/`)
Zero-behavior-change architectural split of the `/desk` monolith while keeping every import, route, theme, and test 100% green:
- Create `src/web_desk/` package:
  - `src/web_desk/builders.py`: all pure `build_desk_*` and `run_desk_*` API functions (currently `web_terminal.py` lines ~24–1199).
  - `src/web_desk/server.py`: `serve_web_terminal` stdlib HTTP server and route dispatch (lines ~1201–1462).
  - `src/web_desk/ui/`: Python fragment modules assembled into one compiled `TERMINAL_HTML` string with a single `<script>` tag and zero external CDNs:
    - `styles.py` (page-specific CSS beyond `src/web_chrome.py`)
    - `shell.py` (HTML layout, header, tab containers, modals)
    - `js_core.py` (state, fetch helpers, command palette, theme/density hooks, modals)
    - `js_radar.py` (Overview, Express, RRG, Ghost SVG, Radar table, Broad Screener, Discover Lenses)
    - `js_book_forensics.py` (Tab 4 Book, Unified Portfolio, Execution Coach, Options Forensics SVGs, Quick Fill)
    - `js_options_hub.py` (Options Scan, Chain Inspector, GEX/Smile/Term SVGs, Heatmap, Options Replay Gym)
    - `js_mission_lab.py` (Tab 5 Mission Lab + Mission Control)
    - `__init__.py` (`build_terminal_html()` → `TERMINAL_HTML`)
- Keep `src/web_terminal.py` as a thin backward-compatible facade re-exporting `TERMINAL_HTML`, `serve_web_terminal`, and every public `build_desk_*` / `run_desk_*` symbol so zero external imports or tests need path rewrites.
- **Verification**:
  - Run full `/desk` + chrome test suite (`test_web_chrome_consistency.py`, `test_web_terminal_ui.py`, `test_replay_gym_ui.py`, `test_unified_portfolio_ui.py`, `test_execution_coach_ui.py`, `test_mission_control_ui.py`) + `mypy src/ --platform linux --config-file mypy.ini`.
  - Confirm `TERMINAL_HTML` has exactly 1 `<script>` block, 0 external CDN URLs, and passes `node --check` on the extracted JS.

### Phase 3B (P2) — Modularize `src/crypto_desk/web_page.py` (~3,494 lines) & `src/decision_hub/web_page.py` (~2,149 lines) + Module-Size Guardrail
Complete the UI modularization across `/crypto` and `/decide` and prevent monolith regression:
- Create `src/crypto_desk/ui/` assembled into one compiled `CRYPTO_HTML` (re-exported by `src/crypto_desk/web_page.py`):
  - `styles.py`, `shell.py`, `js_core.py`, `js_desk_book.py` (Desk/Signals/Carry/Book/Lab/Trade/Plan Journal SVGs), `js_odds.py` (Odds tab), `js_levels.py` (Levels tab), `js_replay.py` (Replay Gym + Command Palette).
- Create `src/decision_hub/ui/` assembled into one compiled `DECIDE_HTML` (re-exported by `src/decision_hub/web_page.py`):
  - `styles.py`, `shell.py`, `js_core.py`, `js_thesis_finder.py` (Freshness, Calendar, Thesis, Finder, Fan/IV-Term SVGs), `js_eval_scorecard.py` (Evaluate, Scorecard, Weekly Review, Modals, Command Palette).
- Add `tests/test_ui_module_budgets.py`:
  - Asserts every file under `src/web_desk/`, `src/crypto_desk/ui/`, `src/decision_hub/ui/`, `src/web_terminal.py`, `src/crypto_desk/web_page.py`, and `src/decision_hub/web_page.py` stays under a clean line budget (e.g. `<= 1,200` lines per UI fragment) and that each compiled HTML page keeps exactly 1 `<script>` block and passes `node --check`.
- **Verification**:
  - Run `tests/test_web_chrome_consistency.py`, `tests/crypto_desk/test_web.py` (including `test_page_escapes_every_server_string_it_inserts`), `tests/test_decision_hub_web_ui.py`, `tests/test_trader_review_ui.py`, `tests/test_replay_gym_ui.py`, `tests/test_execution_coach_ui.py`, `tests/test_ui_module_budgets.py`, and `mypy src/ --platform linux --config-file mypy.ini`.

---

**Start with: Phase 1** *(change this line if you want a different phase)*. Inspect the existing files in that phase first, keep changes modular and strictly typed, add unit + Node.js UI tests, run `pytest` + `mypy`, and open a PR to `main`.
