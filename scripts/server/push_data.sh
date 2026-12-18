#!/usr/bin/env bash
# Copy the desk's data from this Mac or Linux machine to the server (docs/SERVER.md, step 3).
#
#   bash scripts/server/push_data.sh user@server [remote-folder]     # default remote folder: options
#
# Copy from the machine whose data is newest, once, and stop that machine's schedule first: the server then
# owns the books. rsync only sends what changed, so running it again after a failed copy resumes it.
set -euo pipefail

target="${1:?usage: push_data.sh user@server [remote-folder]}"
remote="${2:-options}"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Fold each SQLite write-ahead log into its database so the copy is whole.
for db in paper_trades.db data/*.db; do
  [[ -f "$db-wal" ]] && sqlite3 "$db" "PRAGMA wal_checkpoint(TRUNCATE);" >/dev/null || true
done

items=()
for p in .env data paper_trades.db paper_trades.db.calibration_marker.json paper_trades_crypto.db \
         longterm_plan.json settings.json .oi_snapshot.json trades_log state; do
  [[ -e "$p" ]] && items+=("$p")
done
rsync -az --partial --chmod=go-rwx --info=progress2 --exclude 'cloud_records/' --exclude '*.dataless-*' \
  "${items[@]}" "$target:$remote/"
ssh "$target" "chmod 600 $remote/.env 2>/dev/null; true"
echo "Copied: ${items[*]}"
echo "On the server: cd $remote && bash scripts/server/install_cron.sh"
