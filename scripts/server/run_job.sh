#!/usr/bin/env bash
# Run one scheduled job on the always-on server (docs/SERVER.md).
#
#   run_job.sh <name> <timeout-minutes> <python arguments...>
#
# One copy of a job at a time (a start that finds the last one still running is skipped and logged), a hard
# time limit, and output in logs/server/<name>_<date>.log, kept 60 days. The jobs that src.scheduled_run knows
# are passed through it by the crontab, so their heartbeat (logs/scheduled/heartbeat.json) still feeds the
# 23:10 dead-man's alert and `opt lab capture-health`.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
name="$1"; minutes="$2"; shift 2
export PYTHONPATH="$REPO" PYTHONUTF8=1
mkdir -p logs/server
log="logs/server/${name}_$(date +%F).log"
stamp() { date '+%F %T %Z'; }

if [[ -e state/server_paused ]]; then
  echo "[$(stamp)] paused (state/server_paused exists); skipped" >>"$log"
  exit 0
fi

exec 9>"logs/server/.${name}.lock"
if ! flock -n 9; then
  echo "[$(stamp)] the previous run is still going; skipped" >>"$log"
  exit 0
fi

{
  echo "[$(stamp)] start: $*"
  timeout --kill-after=60 "${minutes}m" "$REPO/.venv/bin/python" "$@"
  rc=$?
  [[ $rc -eq 124 ]] && echo "[$(stamp)] stopped at the ${minutes}-minute limit"
  echo "[$(stamp)] exit=$rc"
} >>"$log" 2>&1

find logs/server -name '*.log' -mtime +60 -delete 2>/dev/null
exit "${rc:-1}"
