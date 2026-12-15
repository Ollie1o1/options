# Cloud recording

Option quotes and analyst estimates cannot be downloaded later: a missed evening is lost. The PC is often off in the
evening, so GitHub records them, and the PC copies in what it lacks the next time it is on.

## What runs where

| Where | What |
|---|---|
| `options-data`, a **private** repository | The scheduled jobs (`.github/workflows/record.yml` and `record_crypto.yml`), their logs, and one file per night and dataset |
| This repository, public | The code: `src/cloud_recorder.py` and `src/cloud_crypto.py` (record), `src/cloud_records.py` (file format and import). No data, ever |
| The PC | A clone in `data/cloud_records/` (ignored by git) |

The jobs need no password or key in this repository. They read this public code and write to their own repository.

## Exact-time starts

GitHub's own schedule cannot be trusted with a two-hour window. On the first night (2026-12-14) it skipped or delayed
every start by 15 to 19 hours, so nothing was recorded in the cloud, with no GitHub incident reported; the Discord
workflow's own schedule ran 9 to 21 hours late over the same week. Like the Discord jobs, the recorders are therefore started
by cron-job.org, which calls GitHub's `workflow_dispatch` at exact times:

```
python scripts/setup_cloud_cron.py --recorders --print-only   # what to create, by hand or:
python scripts/setup_cloud_cron.py --recorders                # needs CRONJOB_API_KEY and GH_DISPATCH_PAT
```

The PAT needs **Actions: Read and write** on `options-data` (adding the repository to the Discord jobs' PAT is enough).
The workflows keep their own schedule as a fallback: a recorded night or day is skipped in seconds.

## The stock and options job

- cron-job.org starts it at 18:10, 18:40, 19:10 and 19:40 ET on weekdays; GitHub's own schedule adds later starts. A
  start before 18:00 ET does nothing, and a finished night is skipped in seconds.
- **Option chains** (18:00-20:00 ET) use the PC's own archive code, settings and source (Yahoo), then the follow-up quotes.
- **Analyst estimates** are recorded by any start after 18:00 ET, even one too late for the chains. The list is the
  watchlists plus every archived symbol. The revisions study needs at least 40 symbols with estimates per snapshot, and
  the watchlists alone gave 38.
- A run that leaves chains or estimates unfinished fails, and GitHub emails the repository owner. What it did get is
  saved, and the next start asks only for the rest.

### Keeping the studies intact

The selector and PoP studies choose expirations from `chain_snapshots`, so the cloud must store what the PC would have.

- Expirations the selector study holds stay in the nightly selection. The PC reads them from its study file. The cloud
  works them out by running the study's own capture on each night's quotes and keeps only the symbol and expiration
  (`state/held.json`). No returns or study results are stored there.
- Earnings dates come from Yahoo's calendar and are labelled `Yahoo Calendar`. They only set warning flags in the study.
- Greeks use the same 4% default rate as the PC, whose rates cache holds no 3-month bill rate.

## The crypto job

It runs every UTC day, weekends included, soon after 00:00 UTC (19:00 ET in winter, 20:00 in summer), with the PC's own
recorders. cron-job.org starts it at 00:12, 00:42, 01:12 and 01:42 UTC, set in UTC so summer time never moves it. It feeds three forward studies that are locked until 2027-06-01:

| Part | Study | Done when |
|---|---|---|
| Crowding snapshot and stated 7-day ranges | `crypto-crowding-odds-forward` | BTC, ETH and SOL are saved |
| Hyperliquid liquidation map | `crypto-liq-map-forward` | 3 maps are saved |
| Long pullback scan | `crypto-pullback-forward` | At least 90% of the coins were read |

- Nothing is recorded from 04:00 UTC on. The crowding study's origin is 00:00 UTC, and a snapshot taken hours later would
  hold information the origin did not have.
- Bybit and Binance refuse US servers, where GitHub runs. The Coinbase premium and the funding gap against other exchanges
  are therefore blank on cloud days. They are shown on the desk only; no locked study reads them.
- On the PC, a coin's day it recorded itself is left alone. Two records follow their study's own rule whichever machine
  made them: the **first** map of a coin's UTC day, and the **earliest** signal of a pullback leg.

## On the PC

Set up once, with a GitHub login that can read the private repository:

```
opt lab cloud-sync --setup https://github.com/<owner>/options-data.git
```

After that, new nights are downloaded and imported when `opt web` opens, when the evening research job or the crypto job
runs (Windows starts a missed run when the computer is next on), and with `opt lab cloud-sync`.

- A symbol's night is copied whole, and only where the PC has no quotes for that symbol and day. Two capture times never mix.
- An analyst action keeps the earliest time either side saw it.
- The session gets the cloud's receipt, marked `recorded in the cloud`. The research job then captures the selector study
  for any archived session of the last 60 days it has not captured, with the earnings dates seen that night.
- `opt lab capture-health` shows the last night the cloud recorded. So does the **Cloud Recorder Health** strip in
  `/desk` Mission Lab (Mission Control), with each part's status and the counts the job reported.
- The evening research job fills what the cloud missed, after the import: the session's analyst estimates (only when the
  archive holds none for it), the Discover lens record, and the crypto crowding log, liquidation map and pullback scan.
  A missed evening is never back-filled with them: estimates and lens lists are only what was known that night.
- The pullback scan rarely logs a row, so each scan leaves a counts-only heartbeat in `data/capture_heartbeats.json`
  (when it ran, coins read, signals logged). The import carries the cloud night's scan over the same way. Mission Control
  calls a study with no fresh rows but a fresh, complete heartbeat with no signals `OK_QUIET` rather than a gap.

## Not recorded in the cloud

Stock picks, Discover lists, theses, news volume and the volatility context still need the PC. Daily stock prices do not
need recording: past days can be downloaded at any time.

## Changing it

- **Extra symbols:** `state/extra_symbols.json` in `options-data`. The cloud cannot see the paper ledger, which adds
  recently traded tickers on the PC.
- **Testing a branch:** set the variable `OPTIONS_REF` (stock job) or `CRYPTO_REF` (crypto job) in `options-data` to the
  branch name, and remove it afterwards.
- **Size:** about 3 MB a night, or roughly 750 MB a year.
