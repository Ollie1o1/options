#!/usr/bin/env bash
# Install (or refresh) the desk's schedule on the server (docs/SERVER.md, step 4).
#
#   bash scripts/server/install_cron.sh           # install, after a check
#   bash scripts/server/install_cron.sh --check   # only the check
#   bash scripts/server/install_cron.sh --remove  # take the desk's lines out
#
# Only the block between the two marker lines is replaced; other crontab lines are kept.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BEGIN="# >>> options desk >>>"
END="# <<< options desk <<<"
cd "$REPO"

current="$(crontab -l 2>/dev/null || true)"
others="$(printf '%s\n' "$current" | sed "/^$BEGIN\$/,/^$END\$/d")"

if [[ "${1:-}" == "--remove" ]]; then
  printf '%s\n' "$others" | crontab -
  echo "Removed the desk's schedule."
  exit 0
fi

problems=0
check() { if eval "$2"; then echo "  ok    $1"; else echo "  MISSING  $1"; problems=$((problems + 1)); fi; }
echo "Checking $REPO:"
check "clock is Eastern ($(date +%Z))" '[[ "$(date +%Z)" == "EST" || "$(date +%Z)" == "EDT" ]]'
check ".venv works" 'PYTHONPATH="$REPO" .venv/bin/python -c "import src.research_capture" 2>/dev/null'
check "flock and timeout" 'command -v flock >/dev/null && command -v timeout >/dev/null'
check "paper ledger (paper_trades.db)" '[[ -s paper_trades.db ]]'
check "chain archive (data/chain_archive.db)" '[[ -s data/chain_archive.db ]]'
check "price history (data/equity_ohlcv.db)" '[[ -s data/equity_ohlcv.db ]]'
check "settings and keys (.env)" '[[ -s .env ]]'
check ".env readable by you only (chmod 600 .env)" '[[ -z "$(find .env -perm /077 2>/dev/null)" ]]'
check "Discord webhook for alerts (DISCORD_WEBHOOK_URL in .env)" 'grep -q "^DISCORD_WEBHOOK_URL=." .env 2>/dev/null'
if [[ "${1:-}" == "--check" ]]; then exit "$problems"; fi
if (( problems )); then
  echo "Fix the lines above first (copy the data: docs/SERVER.md step 3)."
  exit 1
fi

chmod +x scripts/server/run_job.sh
block="$(sed "s#@REPO@#$REPO#g" scripts/server/crontab.txt)"
printf '%s\n%s\n%s\n%s\n' "$others" "$BEGIN" "$block" "$END" | sed '/./,$!d' | crontab -
echo "Installed $(grep -cE '^[0-9*]' scripts/server/crontab.txt) scheduled lines. Logs: $REPO/logs/server/"
