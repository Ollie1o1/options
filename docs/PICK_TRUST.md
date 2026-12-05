# Can I trust a pick? — the Decision Hub trust contract

**Written:** 2026-12-02. Applies to `/decide` ("Find for Me" and "Evaluate My Idea") for stocks, options and crypto.

A pick is only as strong as the evidence behind it. This page says what the code guarantees today, what each pick
source has actually shown, and the date on which each one's forward record can first be read.

## What the code guarantees

| | Guarantee | Where it is enforced | Test |
|---|---|---|---|
| C1 | A pick's evidence label is read from `configs/research_ledger.json` every time. Nothing hand-typed says PROVEN. An unreadable ledger shows nothing as tested. | `src/decision_hub/evidence.py` | `tests/test_decision_hub_evidence.py` |
| C2 | PROCEED needs the exact idea (asset, symbol, side, vehicle) to be a VALIDATED or LEAD rule on a desk that may hold real money. Everything else is **PAPER ONLY**, and its ticket says so. | `evaluate_prebuy_gate` (Tested Edge check) | `test_gate_proceeds_only_with_a_tested_real_money_edge`, `test_evaluate_idea_reports_evidence_for_the_exact_idea` |
| C3 | The live rule is the tested rule: same parameters, same data requirements. | see the table below | see the table below |
| C4 | Inputs are real and fresh. A missing price stays missing; no share spread is assumed; stale data moves a Tier 1 pick to Tier 3 ("REFRESH DATA"), including a stock whose own last close is older than the market's. A provider bar without a price is never stored or filled. | `finder._place_by_evidence`, `engine._evaluate_equity`, `breakout.refresh` | `test_finder_stale_data_cannot_make_tier1`, `test_finder_tier1_needs_the_picks_own_close_to_be_current`, `test_share_spread_is_never_invented`, `test_unfinished_newest_bar_is_not_stored_and_does_not_stop_the_feed` |
| C5 | Every pick shown is recorded with the price it was shown at, and graded by a preregistered rule that cannot run before its date. Stock picks are also recorded each weekday evening the computer is on, whether or not anyone looks. | `src/decision_hub/pick_log.py`, `src/research_capture.py`, `PREREG_DECISION_HUB_PICKS_FORWARD_20261202.md` | `tests/test_pick_log.py`, `test_evening_job_records_tonights_stock_picks` |
| C6 | Not code: whether the picks make money. That arrives on the read dates below and cannot be hurried. | — | — |

## Each pick source

| Source (`signal_id`) | Ledger status | Live = tested? | Real money | First forward read |
|---|---|---|---|---|
| `core_sleeve` — VM_OUTLOOK_TOP3 ETF sleeve | VALIDATED (drawdown control; Sharpe gain not distinguishable from zero) | Yes: live weights replay the backtest (`tests/outlook/test_vm_rotation_parity.py`) | Yes, TFSA, shares | Pick log 2027-06-01 |
| `equity_pullback` — uptrend pullbacks | LEAD (positive return, no excess over SPY on the same days) | Yes: live scanner (`src/radar/scanners.py`) matches the study rule (`>SMA200`, `12-1m > 0`, `RSI2 < 10`, `3d <= -3%`, `$20M` median dollar vol, trailing-20 `bad_jump_mask`, `<=10d` earnings flag) (`tests/equity_playbooks/test_pullback_parity.py`) | Yes, TFSA, shares | Discover lenses 2027-05-25; pick log 2027-06-01 |
| `spy_o1_bull_put` — SPY 60–120 DTE 5%-wide bull put | LEAD (passes only with limit fills, k ≤ 0.35) | Yes: −0.25 delta ± 0.08, 5%-of-spot width, ≤ 25% friction, no delta → no pick (`O1RuleParityTest` and Evaluate `bull_put_spread`). Fill quality is unmeasured: 0 real fills (adverse-selection markout tracked via `opt lab log-markout`) | Taxable account only (`bull_put_spread` vehicle in Evaluate or Stocks desk; TFSA blocked; SPY shares stay PAPER ONLY) | O1 fill experiment at 20 fills; pick log 2027-06-01 |
| `btc_trend_long` — Bitcoin long lean | LEAD (2014–2019 only) | Yes: the finder calls `coin_call.rule_lean`, the same lean the study estimator imports; 100 complete daily bars; 2×ATR stop (`test_finder_crypto_lean_uses_the_tested_rule`) | **No**, paper-only desk | Coin-call log 2028-01-03 |
| `eth_trend_long` — ETH long lean | LEAD (2016–2019 only) | As above | **No**, paper-only desk | Coin-call log 2028-01-03 |
| `crypto_funding_carry` — spot-perp carry | CLOSED (positive only if every order fills passively) | — | **No** | Pick log 2027-06-01 (Tier 2 only) |
| `equity_lens_confluence` — 2+ Discover lenses agree | Untested (the ensemble study of combined features was NULL) | — | Paper only, by the gate | Pick log 2027-06-01 |
| `crypto_compass_confluence` — 3+ compass pillars agree | Untested (momentum, washout and squeeze playbooks failed) | — | **No** | Pick log 2027-06-01 |
| `my_idea` — anything typed into Evaluate | Untested by definition | — | Paper only, by the gate | Your journal (Proof Sprint) |

## Stop rules for the core sleeve

Written before the first forward session: REVIEW past the worst backtest drawdown (17.33%), PAUSE past 1.5× it.
`python -m src.outlook.sleeve_guard` reports the state only, never a return (`docs/CORE_SLEEVE_STOP_RULES.md`).

## The contract ranker in Evaluate

"Contracts Ranked by Structure Score (untested)" scores real quoted contracts on friction, payoff, volatility,
market-implied (risk-neutral) odds and budget fit (`src/decision_hub/chain_ranker.py`). It chooses how to express
an idea, never whether the idea is good, and it cannot lift anything past PAPER ONLY: only an exact match to the
registered O1 spread keeps the tested vehicle id (`bull_put_spread`). Its weights have never been tested against
outcomes, and the last contract score of this kind (`quality_score`) did worse than taking every trade
(`docs/PROFITABILITY_FINDINGS.md`). The ranker is a pure function of a quoted chain and a thesis, so a test can
replay it over `data/chain_archive.db` rather than wait for logged Evaluate clicks; that test is not registered.

## Every probability, checked or not

Each probability the desks show is listed in `configs/probability_labels.json` with whether it has been checked against
what happened: CHECKED, FAILED CHECK, UNCHECKED or DESCRIPTIVE. A status tied to a study is read from the research
ledger each time. `opt odds labels` lists them; the Decision Hub's Evaluate page shows them under "How far to trust these
numbers", and the screener prints its PoP line's label under every report.

- **Checked:** the crypto Odds (BTC, ETH) and the ETF Odds (`docs/RESULT_CRYPTO_ODDS_CALIBRATION_20261204.md`,
  `docs/RESULT_EQUITY_ODDS_CALIBRATION_20261204.md`).
- **Failed:** the single-stock Odds at one week (narrowly), the Crypto Trade Lab's fat-tail paths, and the Decision Hub's
  20-day-volatility scenarios.
- **Unchecked prices, not forecasts:** the screener's PoP/PoT, the Decision Hub market odds and the coin call's option
  odds. Options priced about 1.1x (BTC) to 1.3x (SPY) the moves that happened. The screener's odds get a forward check
  read on 2027-06-01 (`docs/PREREG_SCREENER_POP_FORWARD_20261204.md`).
- **Unchecked screener score inputs (locked until 2027-03-01):** the short-interest bonus, 48-hour macro event penalty,
  VIX regime multipliers, and GEX score inside `options_screener.py` are labelled `UNCHECKED` in `opt odds labels` and
  the Decision Hub trust box. Changing them now would contaminate the locked selector study, so each is tested on fresh
  data or set to zero only after `2027-03-01`.

## Access and accounts

- Wealthsimple TFSA: shares and ETFs; no spreads or short positions. The O1 spread is taxable-account only.
- Hyperliquid: its terms are reported to exclude residents of Ontario and the United States. Check the current terms
  before using any real account. The crypto desk stays paper only either way.

## What would make a source more trustworthy

A source moves up only through its own registered test, never through this page or a good month. The pick log's read
(2027-06-01) can flag drift in Tier 1 or justify registering a test for a Tier 2 signal; it cannot promote anything
by itself.
