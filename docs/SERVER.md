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
assumes you can run `ssh user@server`.

## 2. Install the code (on the server)

```
curl -fsSLO https://raw.githubusercontent.com/Ollie1o1/options/main/scripts/server/bootstrap.sh
bash bootstrap.sh
```

This installs Python 3.12, clones the code to `~/options`, builds `.venv` from `requirements-lock.txt` and sets the
server's clock to Eastern time, so every time in the schedule is a market time.

## 3. Copy the data (once, from the machine whose data is newest)

The Windows PC runs the research capture, so its `data/` is normally the newest. Stop that machine's schedule
first, so the books are never written in two places:

- **Windows PC:** `scripts\install_archive_task.ps1 -All -Remove`, `scripts\install_windows_tasks.ps1 -Uninstall`,
  `scripts\install_crypto_task.ps1 -Uninstall`, then
  `powershell -ExecutionPolicy Bypass -File scripts\server\push_data.ps1 -Target user@server`
- **Mac:** stop the LaunchAgents
  (`for a in maintenance auto-log-equity enforce-exits crypto-auto-log crypto-enforce-exits predmarkets; do launchctl bootout gui/$(id -u)/com.ollie.options.$a; done`),
  then `bash scripts/server/push_data.sh user@server`

Both copy `data/`, the paper ledgers, `.env` (keys and the Discord webhook) and the small state files.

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

## Watching it from the phone

- The 23:10 ET `notify --check` sends a Discord alert when a nightly capture failed or went stale (the dead-man's
  switch). Silence on Discord with no alert means the night was recorded.
- `ssh user@server 'cd options && .venv/bin/python -m src.cli.main lab capture-health'` shows every study's last
  capture.
- Paper studies, counts only: `.venv/bin/python -m src.o1_paper status` and
  `.venv/bin/python -m src.crypto_desk.trend_paper status` (`docs/PREREG_O1_PAPER_FORWARD_20261218.md`,
  `docs/PREREG_CRYPTO_TREND_PAPER_FORWARD_20261218.md`). Their decisions appear in `opt lab interim` every two weeks.
- Pause everything: `touch ~/options/state/server_paused`; resume: remove that file.

## Known risk

Yahoo limits requests by address, and some hosting addresses are limited harder than a home connection. The GitHub
recorder fetches chains from Yahoo without trouble, but check the first week's `logs/server/maintenance_*.log` and
`chain_archive_*.log` for `Rate limited`. If a provider's addresses are blocked, move to another provider; do not
rotate addresses or user agents.
