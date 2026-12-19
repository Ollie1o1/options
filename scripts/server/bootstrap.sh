#!/usr/bin/env bash
# Prepare a fresh Ubuntu 24.04 server to run the desk (docs/SERVER.md, step 2). Run it on the server as your
# normal user, not root:
#
#   curl -fsSLO https://raw.githubusercontent.com/Ollie1o1/options/main/scripts/server/bootstrap.sh
#   less bootstrap.sh && bash bootstrap.sh
#
# Installs Python 3.12 (the version CI tests), clones the code to ~/options, builds .venv from
# requirements-lock.txt and sets the clock to Eastern so the crontab's times are market times.
# It installs no schedule: that waits until the data is copied (install_cron.sh).
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/Ollie1o1/options.git}"
DEST="${DEST:-$HOME/options}"

sudo apt-get update -q
sudo apt-get install -y -q git python3.12 python3.12-venv sqlite3 rsync cron util-linux coreutils
sudo timedatectl set-timezone America/New_York
sudo systemctl enable --now cron

if [[ ! -d "$DEST/.git" ]]; then
  git clone -q "$REPO_URL" "$DEST"
fi
chmod 700 "$DEST"          # the owner's alone: .env and the ledgers will live here
cd "$DEST"
git pull -q --ff-only origin main
python3.12 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements-lock.txt
PYTHONPATH="$DEST" .venv/bin/python -c "import src.research_capture, src.daily_archive, src.maintenance, src.cloud_records"
mkdir -p logs/server state

echo
echo "Code ready in $DEST (clock: $(date +%Z))."
echo "Next: copy the data from the PC (docs/SERVER.md, step 3), then: bash scripts/server/install_cron.sh"
