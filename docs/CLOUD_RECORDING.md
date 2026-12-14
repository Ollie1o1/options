# Cloud recording

Option quotes and analyst estimates cannot be downloaded later: a missed evening is lost. The PC is often off in the
evening, so GitHub records them, and the PC copies in what it lacks the next time it is on.

## What runs where

| Where | What |
|---|---|
| `options-data`, a **private** repository | The scheduled job (`.github/workflows/record.yml`), its logs, and one file per night and dataset |
| This repository, public | The code: `src/cloud_recorder.py` (records) and `src/cloud_records.py` (file format and import). No data, ever |
| The PC | A clone in `data/cloud_records/` (ignored by git) |

The job needs no password or key in this repository. It reads this public code and writes to its own repository.

## The nightly job

- It starts several times between 18:00 and 20:00 ET, because GitHub can start a scheduled run late or skip it. A start
  before 18:00 ET does nothing, and a finished night is skipped in seconds.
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

## On the PC

Set up once, with a GitHub login that can read the private repository:

```
opt lab cloud-sync --setup https://github.com/<owner>/options-data.git
```

After that, new nights are downloaded and imported when `opt web` opens, when the evening research job runs (Windows
starts a missed run when the computer is next on), and with `opt lab cloud-sync`.

- A symbol's night is copied whole, and only where the PC has no quotes for that symbol and day. Two capture times never mix.
- An analyst action keeps the earliest time either side saw it.
- The session gets the cloud's receipt, marked `recorded in the cloud`. The research job then captures the selector study
  for any archived session of the last 60 days it has not captured, with the earnings dates seen that night.
- `opt lab capture-health` shows the last night the cloud recorded.

## Not recorded in the cloud

Stock picks, Discover lists, theses, news volume and the volatility context still need the PC. Daily stock prices do not
need recording: past days can be downloaded at any time.

## Changing it

- **Extra symbols:** `state/extra_symbols.json` in `options-data`. The cloud cannot see the paper ledger, which adds
  recently traded tickers on the PC.
- **Testing a branch:** set the variable `OPTIONS_REF` in `options-data` to the branch name, and remove it afterwards.
- **Size:** about 2.5 MB a night, or roughly 600 MB a year.
