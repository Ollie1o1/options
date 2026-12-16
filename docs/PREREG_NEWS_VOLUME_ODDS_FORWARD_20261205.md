# Do unusual headline-count days precede wider moves than Odds expect? — PREREGISTRATION

**Registered:** 2026-12-05
**Study ID:** `news-volume-odds-forward`
**Status:** LOCKED until **2027-06-01**
**Estimator:** `src/odds/news_volume_forward.py` (`record` nightly, `read` locked until 2027-06-01)
**Data window:** Forward origins starting **2026-12-07** through **2027-05-31**.

## Question

Using headline counts only (ignoring sentiment, which already failed), do stock sessions flagged for unusual headline volume precede 5-session moves outside the Equity Odds 80% and 95% ranges more often than unflagged sessions?

## Signal & Point-in-Time Rules

1. **Nightly archiving:** `src/research_capture.py` archives deduplicated daily headlines per symbol in the frozen study universe into `data/news_archive.db` (`src/news_archive.py`).
2. **Baseline & flag:** On each origin session `t`, compute `count_24h` (deduplicated headlines on `t`) and the trailing 30-session median strictly before `t`. At least 15 archived baseline sessions are required before flagging (no retroactive backfill). Flagged when `count_24h >= 5` and `count_24h / max(median, 1.0) >= 3.0`.
3. **Baseline Odds logged at origin:** 5-session 80% and 95% log-return bands from `src/odds/equity_model.forecast` using prices strictly up to `t`, appended to `data/news_volume_forward_log.jsonl`.
4. **Lock:** `read` raises `ReadLocked` before `2027-06-01`.

## Pass / Fail Rule

Compare 5-session 80% band breach rates (`flagged - unflagged`) with a 10,000-draw origin-date-clustered bootstrap 95% CI (`BOOT_SEED = 20261206`); 95% band breach rate is reported alongside.

- **PASS:** 80% breach-rate difference 95% CI lower bound `> 0` with at least 30 flagged stock-sessions.
- **Effect on the desk:** Display-only `[UNCHECKED]` warning until 2027-06-01. If PASS, upgrades the warning label to `CHECKED` (and justifies registering a range-widening model test).

## Amendment 2026-12-16: sequential reads

`news-volume-odds-forward`: read every two weeks under its pass bar from 2026-12-16. See `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`. The text above is left as registered.
