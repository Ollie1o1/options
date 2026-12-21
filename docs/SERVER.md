# The always-on server

Since 2026-12-18 the desk is meant to run without a PC or laptop being on. One small Linux server runs every
scheduled job the Windows PC and the Mac used to run: the chain archive, the evening research capture, the
crypto recorders, the paper books' entries and exits, and the phone alerts. The GitHub cloud recorders
(`docs/CLOUD_RECORDING.md`) keep running as the backup for the chains, estimates and crypto studies.

Why a server and not only GitHub Actions: the studies keep their state in about 14 GB of SQLite databases
(`data/`), several over GitHub's 100 MB file limit, and the research capture reads them every night. A server
keeps that state on its own disk and runs the same code as CI (Linux, Python 3.12) unchanged.

## 1. Rent the server

Any provider with Ubuntu 24.04, 2 or more vCPUs, 4 GB of memory and **at least 40 GB of disk** (the data is about
14 GB and grows). Small plans cost roughly $5-10 a month. Add your SSH key when you create it; the rest of this page
assumes you can run `ssh user@server`. Turn on the provider's automatic daily backups (about 20% more a month): they
are the only copy of the whole 14 GB if the disk fails. Step 6 adds a free off-site copy of the small records.

## 2. Install the code (on the server)

```
curl -fsSLO https://raw.githubusercontent.com/Ollie1o1/options/main/scripts/server/bootstrap.sh
bash bootstrap.sh
```

This installs Python 3.12, clones the code to `~/options`, builds `.venv` from `requirements-lock.txt` and sets the
server's clock to Eastern time, so every time in the schedule is a market time.

## 3. Copy the data (from every machine that ran part of the schedule)

The two machines hold different things: the Windows PC ran the research capture (chain archive, the forward studies,
`data/interim_looks.jsonl`, the crypto shadow book), and the Mac ran the paper books (`paper_trades.db`,
`paper_trades_crypto.db`, `data/candidates.db`, prediction markets). Copy from **both**, in either order. Stop each
machine's schedule first, so the books are never written in two places:

- **Windows PC:** `scripts\install_archive_task.ps1 -All -Remove`, `scripts\install_windows_tasks.ps1 -Uninstall`,
  `scripts\install_crypto_task.ps1 -Uninstall`, then
  `powershell -ExecutionPolicy Bypass -File scripts\server\push_data.ps1 -Target user@server`
- **Mac:** stop the LaunchAgents
  (`for a in maintenance auto-log-equity enforce-exits crypto-auto-log crypto-enforce-exits predmarkets o1-paper; do launchctl bootout gui/$(id -u)/com.ollie.options.$a; done`),
  then `bash scripts/server/push_data.sh user@server`

Each copies `data/`, the paper ledgers, `.env` (keys and the Discord webhook) and the small state files. A file
already on the server is replaced only when the machine's copy is **newer**, so the order does not matter and an old
copy never overwrites the other machine's newer books. The estimates archive is **merged** instead
(`scripts/server/merge_estimates.py`): each machine archived snapshots on days the other lacks, and the revisions read
on 2027-01-15 needs four snapshots 21 days apart (the Mac holds 2026-10-14, 11-09 and 11-30). The server folder is
made readable by your account only.

## 4. Start the schedule (on the server)

```
cd ~/options
bash scripts/server/install_cron.sh --check   # every line should say ok
bash scripts/server/install_cron.sh
```

The schedule is `scripts/server/crontab.txt`: the union of the PC's tasks and the Mac's paper-book jobs, at the same
Eastern times. Each job runs through `scripts/server/run_job.sh`: one copy at a time, a time limit, a log per job and
day in `logs/server/`. The server pulls `main` at 05:50 each morning, as the cloud recorders do.

## 5. Optional: import the cloud recorder's nights

So a night the server misses is filled from the GitHub recorder, give the server read access to `options-data`
(a fine-grained token with Contents: Read on that one repository) and run
`.venv/bin/python -m src.cli.main lab cloud-sync --setup https://github.com/Ollie1o1/options-data.git`.
The research job then imports each night before it runs, as it did on the PC.

## 6. Off-site copy of the records that cannot be fetched again

The paper books and the forward studies' own records (about 13 MB as text) are pushed each night at 01:15 ET to the
`server-backup` branch of the private `options-data` repository, so a lost server never loses a locked study. Make a
fine-grained token with **Contents: Read and write** on `options-data` only, then on the server:

```
cd ~/options && .venv/bin/python -m src.server_backup --setup https://x-access-token:TOKEN@github.com/Ollie1o1/options-data.git
```

The daily system check says so if the copy is missing or more than two days old. To rebuild the records on a new
server: set it up the same way, then `.venv/bin/python -m src.server_backup --restore ~/restored` and move the files
into place before installing the schedule.

## Watching it from the phone

- **08:40 ET every day, "System check"** (`src/daily_digest.py`): every server job's runs, failures and any start
  that did not happen, the capture pipeline, each locked study's recorder, the cloud recorder, the two-week reads'
  decisions, the paper studies' counts, reads due in the next 30 days and disk space. Problems are listed first and
  the title says ATTENTION. Counts and decisions only. `python -m src.daily_digest` prints it.
- **Read days** (`src/read_days.py`, 23:50 ET): each registered final read runs once on or after its date; the
  verdict goes to Discord and the full output stays in `data/read_days/`. A read that fails is tried again the next
  night. A study that the two-week reads stop or close is announced once. `python -m src.read_days list` shows what
  is due when.
- The 23:10 ET `notify --check` sends a Discord alert when a nightly capture failed or went stale (the dead-man's
  switch). Silence on Discord with no alert means the night was recorded.
- `ssh user@server 'cd options && .venv/bin/python -m src.cli.main lab capture-health'` shows every study's last
  capture.
- Paper studies, counts only: `.venv/bin/python -m src.o1_paper status`,
  `.venv/bin/python -m src.crypto_desk.trend_paper status` and `.venv/bin/python -m src.crypto_desk.trend_etf_paper status`
  (`docs/PREREG_O1_PAPER_FORWARD_20261218.md`, `docs/PREREG_CRYPTO_TREND_PAPER_FORWARD_20261218.md`,
  `docs/PREREG_CRYPTO_TREND_ETF_PAPER_20261221.md`). Both trend books catch up late weeks from completed bars; an O1 week
  that is missed is never back-filled. Their decisions appear in `opt lab interim` every two weeks.
- Pause everything: `touch ~/options/state/server_paused`; resume: remove that file.

## Known risk

Yahoo limits requests by address, and some hosting addresses are limited harder than a home connection. The GitHub
recorder fetches chains from Yahoo without trouble, but check the first week's `logs/server/maintenance_*.log` and
`chain_archive_*.log` for `Rate limited`. If a provider's addresses are blocked, move to another provider; do not
rotate addresses or user agents.
