# Options Desk — working notes for agents

## Environment (Windows)
- Use `.venv\Scripts\python.exe` (Python 3.12). It has pytest, mypy, streamlit and textual, and it is the
  interpreter the scheduled archive tasks run. The older `venv\` and the system Python lack pieces.
- Tests: `.venv\Scripts\python.exe -m pytest <paths> -q`. If the default temp folder is not writable, add
  `-p no:cacheprovider --basetemp <writable folder>`. There is no pytest-xdist.
- CI (Linux, Python 3.11/3.12, `pytest tests/ -m "not network"` plus `mypy src/ --config-file mypy.ini`) is the
  authority. Some tests fail only on Windows (cp1252 file reads, SQLite temp-file locks).
- Type check changed files: `.venv\Scripts\python.exe -m mypy <files> --config-file mypy.ini`.

## Run
- Dashboard: `streamlit run src/dashboard.py`. CLI: `opt ...` (see `docs/COMMANDS.md`).
- Web app: `opt web` opens the front page `/now` (`src/now_desk/`). Every screen of every page is listed once in `src/web_nav.py`
  under five sections (Now, Ideas, Evaluate, Book, Research); a new screen gets its entry there. The front page
  records no picks and starts no orders; the only rows it changes are paper trades that are due to close.
- Each market has one colour and one mark, set in `src/web_nav.py` (`data-market` on `<html>`); a row or card on a shared screen gets
  `mkIcon(kind)`. Engine codes never reach a page as they are: `src/web_words.py` gives the words, and a new code gets an entry there.
  Button, slider and loading behaviour is shared in `src/web_feel.py`.
- Page speed is kept in `src/web_pace.py`. A module a page first imports inside a function goes in `ENGINES` (loading from several requests
  at once deadlocks); a slow request that reads only stored data goes in `STORED`. `CryptoDesk._lock` is held for a whole market scan, so
  never take it to answer a page. Look coins up with `crypto_desk.db.candles_of`, not `UPPER(coin) = ?`.
- A stored option quote is only used against the share price it was quoted at: `chain_data.quotes_fit_price` and `old_quote_note`.
- A stored quote's `dte` counts from the evening it was taken and is for pricing only. Anything a person reads, and any comparison with
  days to earnings or a holding period, uses `chain_data.days_left`.
- What needs a refresh before a page is used is decided in one place, `src/data_status.py`, and shown under the tabs of every
  page (`/now/api/data`, drawn by `src/web_nav.py`). A new data source a screen depends on gets an item there. Long updates run
  inside `data_status.refreshing(...)`, which refuses a second run.
- What points up, points down, can hurt either way and was not checked is worked out in one place: `src/both_sides.py` for stocks,
  `src/crypto_desk/coin_sides.py` for coins, drawn by `src/both_sides_ui.py` on the Ticker card, Coin page and Evaluate, in the
  Discover table, and by `opt card` and `opt crypto levels`. A sign's test status comes from the research ledger, never from its
  sentence; signs built on the same information share a `kind`; a missing input goes under "Not checked".
- Every price chart goes through `pcMount` in `src/price_chart_ui.py` (names, shapes, volume, range ahead, gaps). A page hands over
  data and words only: the coin's in `src/crypto_desk/ui/js_price_map.py`, the stock's `cardChartSpec` in `src/web_desk/ui/js_radar.py`.
  A shaded range always says whether it was tested; the stock one comes from stored option prices or is not drawn. The stock store
  has no opening prices, so no stock candles. The replay chart gets nothing after its last bar.
- Paper journal trades in shares or coins with a stop or exit date close themselves (`src/decision_hub/paper_exits.py`, run by
  the front page and the maintenance job). Only rows logged with `auto_exit = 1`; never real trades, options or older rows.
- One trade's risk limit is `gate.trade_risk_limit`: the profile's figure, at most 4% of the account. Cheapest options
  (`src/decision_hub/cost_board.py`) ranks cost against the usual move, never direction.
- Crypto desk (Option B, ring-fenced in `src/crypto_desk/`): `opt crypto`, `opt crypto tui`, or `/crypto` under
  `opt web`. Guide: `docs/CRYPTO_DESK.md`. Never show shadow-book results before 2027-06-01; counts only.
- Odds (move size, never direction): `opt odds stock SPY`, `opt crypto odds BTC`, `opt odds labels`. Guide `docs/ODDS.md`.
- Crypto trade card (target before stop vs geometry and fee break-even): Levels or the Coin page, or `opt crypto card BTC --side long --stop PX
  --target PX`; journal `opt crypto plans`. What history measured per line kind lives in `src/crypto_desk/report_cards.py`
  (keep it in step with the RESULT docs). Binance 15m/OI history: `opt crypto intraday-history download` into
  `data/crypto_intraday/` (set `CRYPTO_INTRADAY_DIR` to the main folder's copy when working in a worktree).
  Labels live in `configs/probability_labels.json`; a new probability on any screen gets an entry there.
- One answer per desk: `src/core_sleeve.py` feeds both Today and Decide, `coin_call.trend_call` leads the crypto Desk tab, and
  `src/crypto_desk/research_gate.py` stops closed playbooks being staged (a new playbook gets its study id there). Evaluate's
  1 to 3 day cost check is `src/decision_hub/cost_check.py`.
- Data health: `opt lab capture-health`. Rebuild the historical weekly replay quotes after new OPRA downloads:
  `opt lab replay-archive`.
- Always-on server (owner's direction 2026-12-18: no PC or laptop needs to be on): `docs/SERVER.md`, schedule in
  `scripts/server/crontab.txt`, logs in `logs/server/`. Only one machine runs the schedule; keep the crontab in step with
  the Windows tasks below when either changes. Final reads run themselves there on their dates (`src/read_days.py`;
  a new dated read gets an entry in its `READS`), and `src/daily_digest.py` posts the 08:40 ET system check.
- Scheduled jobs run windowless (`pythonw -m src.scheduled_run <job>`); their output is in
  `logs/scheduled/<job>_<date>.log`. Re-register tasks with `scripts/install_archive_task.ps1 [-Research]`.
- `chain_snapshots` is what the locked selector and PoP studies choose expirations from: never add rows to it. Later
  quotes of dropped contracts go to `chain_followups`. The 22:30 ET research run is the one that gets US prices; a
  missed evening is caught up at the next start (`src/research_capture.py::catch_up`), never by back-filling picks.
- Quotes stored during the day ("Update options data") are for the screens. After 16:15 ET the evening run fetches those symbols again and
  replaces them; a study skips them through `chain_archive.daytime_symbols`. A bought-out ticker leaves the nightly run by itself
  (`breakout.refresh.inactive_ohlcv_tickers`), so one dead company no longer holds up a record.
- Cloud recording (`docs/CLOUD_RECORDING.md`): the private `options-data` repo records chains, estimates and the crypto
  studies each night with this repo's code from `main`, so a change to `daily_archive`, `chain_archive`, `estimates_archive`,
  `crowding_archive`, `crowding_forward`, `liq_map` or `pullback_forward` also changes those jobs.
  This repo is public: never put market data or study records in it, its Actions cache, artifacts or logs.
- Core sleeve stop rules: `python -m src.outlook.sleeve_guard` (state only; never print the sleeve's forward returns).

## Research rules
- Start at `docs/RESEARCH_LEDGER.md`. Register a study in `configs/research_ledger.json` and commit its
  preregistration before running the estimator; regenerate the page with `python -m scripts.research_ledger`.
- Owner's rule (2026-12-16): nothing waits a year, or weeks at a time, unless there is truly no other way. Do the work
  today instead of proposing it. Prefer unspent existing data to forward collection; when only forward data will do,
  register two-week sequential looks from the start, size the universe so the minimum sample fills in weeks, and set a
  final read within months, never past a year. Say plainly when something cannot be sped up, and why.
- Forward studies have final read dates (selector 2027-03-01, Discover lenses 2027-05-25, sector-relative 2027-06-01,
  crypto shadow book 2027-06-01, crypto pullbacks 2027-06-01, crypto coin calls 2027-06-01, O1 paper 2027-06-01,
  crypto trend paper 2027-06-01, crypto trend through ETFs 2027-06-01, revisions 2027-01-15) and are read early only through `src/interim_reads.py` (`opt lab interim`; `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`):
  one look every two weeks against a bar fixed in advance. Never print or summarize a running study's returns,
  interval or statistic, and never look outside that schedule; a study that stopped shows its registered read.
- What a stopped study leads to is fixed in advance: bull puts and O1 `docs/DECISION_RULE_20261015.md`, the BTC/ETH
  trend paper book `docs/DECISION_RULE_CRYPTO_TREND_20261218.md`. Follow those; never decide real money after a result.
- Historical grids listed under "Data already read" in the ledger are spent; a new question needs fresh data.
- `data/equity_ohlcv.db` closes are split and dividend adjusted; never compare them raw against option strikes.

## UI conventions (Streamlit)
- Escape dollar amounts with `md_dollars()` (`src/topdown/scenario_web.py`) in any markdown that can hold two
  amounts; otherwise Streamlit renders the text between them as LaTeX.
- Keep a missing or one-sided quote unavailable. Never fill, interpolate or carry a price forward.
- Comparison cards are one `st.columns` column each so narrow screens stack them in the same order.
