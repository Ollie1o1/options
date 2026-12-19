#!/usr/bin/env bash
# Copy the desk's data from this Mac or Linux machine to the server (docs/SERVER.md, step 3).
#
#   bash scripts/server/push_data.sh user@server [remote-folder]     # default remote folder: options
#
# Run it on every machine that ran part of the schedule, after stopping that machine's schedule, in any order:
# a file already on the server is replaced only when this machine's copy is newer (rsync --update), so one
# machine's older copy never overwrites the other's newer books. Estimate snapshots are merged, not copied over,
# because each machine archived days the other lacks. rsync only sends what changed, so a rerun resumes.
set -euo pipefail

target="${1:?usage: push_data.sh user@server [remote-folder]}"
remote="${2:-options}"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Fold each SQLite write-ahead log into its database so the copy is whole.
for db in paper_trades.db paper_trades_crypto.db data/*.db; do
  [[ -f "$db-wal" ]] && sqlite3 "$db" "PRAGMA wal_checkpoint(TRUNCATE);" >/dev/null || true
done

items=()
for p in .env data paper_trades.db paper_trades.db.calibration_marker.json paper_trades_crypto.db \
         longterm_plan.json settings.json .oi_snapshot.json trades_log state; do
  [[ -e "$p" ]] && items+=("$p")
done
# The folder is the owner's alone: the keys in .env and the ledgers are never readable by other accounts.
ssh "$target" "mkdir -p $remote/import && chmod 700 $remote"
# --progress, not --info: macOS ships openrsync, which has no --info.
rsync -azu --partial --progress --chmod=go-rwx \
  --exclude 'cloud_records/' --exclude '*.dataless-*' --exclude 'estimates_archive.db*' \
  "${items[@]}" "$target:$remote/"

if [[ -f data/estimates_archive.db ]]; then
  copy="import/estimates_archive_$(hostname -s).db"
  rsync -az --partial "data/estimates_archive.db" "$target:$remote/$copy"
  ssh "$target" "cd $remote && PYTHONPATH=. .venv/bin/python scripts/server/merge_estimates.py $copy"
fi
ssh "$target" "chmod 600 $remote/.env 2>/dev/null; true"
echo "Copied: ${items[*]}"
echo "On the server, after the last machine: cd $remote && bash scripts/server/install_cron.sh"
