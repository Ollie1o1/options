# Does paying for a later expiration help over the same holding window? — REGISTRATION

**Frozen 2026-11-28, before any outcome of this comparison was computed.** Committed on its own before the
estimator ran. Historical paper comparison; no real-money authority.

## What has already been seen

- `docs/PAPER_CALL_COMPARISON.md` read out a different question (tighter spread vs nearest strike, same
  expiration) on the same weekly grid and symbols. Its near-month baseline arm is reused here unchanged, so
  the near-month arm's one-week returns are partly known. The later-expiration arm has never been selected or
  marked on this grid.
- February–April 2026 supplied the worked examples (`src/topdown/replay_examples.py`) and stays excluded.

## Data

- `data/databento_opra.db`, OPRA `cbbo-1m` snapshots at **15:45 Eastern** (`dataset='OPRA.PILLAR'`), and the raw
  Alpaca minute bar ending at the same time from `data/intraday/<SYM>/<YYYY-MM>.parquet` for the stock price.
- Symbols **SPY, QQQ, IWM**. Entry Wednesdays from **2025-01-08 through 2026-09-23** (the call-comparison grid).
  Exclude any case whose entry or exit falls in **2026-02-01..2026-04-30**. Missing snapshots, holidays and early
  closes stay in the coverage counts as missing outcomes.
- Quote filters are those of the call comparison: standard-looking call ID, bid > 0, ask ≥ bid, at least one
  displayed contract on each side, snapshot timestamp equal to 15:45 ET.

## Rule (fixed)

1. **Earlier arm** = the call-comparison baseline: expiration closest to 30 calendar days among 23–39 days
   (ties earlier) with candidates within 4% of spot; strike nearest spot (ties lower strike).
2. **Later arm**: same symbol, same entry snapshot. Expiration closest to **90 calendar days among 70–120**
   (ties earlier) with candidates within 4% of spot. Strike whose Black–Scholes delta (mid-price IV, 4% rate,
   zero dividend yield) is closest to the earlier arm's delta; must be within **0.05**, otherwise the case is
   `no_later_match`. Ties go to the strike nearest spot, then the lower strike.
3. **Same exit date for both arms.** Primary hold **7 calendar days** (next Wednesday 15:45). Secondary hold
   **21 calendar days** on the same entries (reported separately; the earlier arm then has 2–18 days left).
4. Costs: buy at the ask, sell at the bid, **$1 per contract per side**. Wider-spread sensitivity widens both
   half-spreads by 50%. Shares benchmark: the same starting dollars in fractional shares, 5 bps per side, plus
   a delta-matched share position (`100 × entry delta`) reported in dollars only.

## Outcomes and statistics

- Per arm return = after-cost P&L ÷ starting dollars (ask × 100 + entry fee).
- **Primary statistic**: later-arm return minus earlier-arm return, averaged first within each date across
  symbols, then equally across dates. 95% **four-week moving-block** interval resampling the full weekly grid,
  keeping missing and excluded weeks so blocks never join weeks on opposite sides of a gap. Same for the
  wider-spread sensitivity and for each arm minus equal-dollar shares.
- Reported alongside: mean, median and 10th-percentile return for each arm and shares; share of cases losing at
  least 25% of starting dollars; worst case; missing outcomes by reason; per-year (2025, 2026) estimates.
- **Reading**: an interval entirely above zero means the later expiration returned more per dollar paid in this
  sample; entirely below zero means it returned less; otherwise the sample does not separate them. The result is
  limited to three index ETFs, near-the-money calls, these dates and these cost assumptions.

**Estimator:** `scripts/paper_expiry_comparison.py` (`opt --json lab study expiry-comparison --out audit.json`).
**Result:** `docs/RESULT_LATER_EXPIRY_20261128.md`.
