#!/usr/bin/env bash
# Daily database backup, run by the API when BACKUP_DAILY=true (app/core/backup_schedule.py) or by
# launchd (scripts/install_nightly_backup.sh) when the project is outside a protected folder. Backs up the database,
# proves the copy restores with its audit chain intact (scripts/backup_db.py check), keeps the newest
# BACKUP_KEEP backups (default 14) and records the last success in backups/last_success.json, which
# /metrics reports as medswin_backup_last_success_timestamp_seconds. Logs to logs/backup.log.
# Exit 0 ok, 1 the backup failed, 2 the backup did not restore intact (it is kept for inspection).
set -uo pipefail
cd "$(dirname "$0")/.."
KEEP=${BACKUP_KEEP:-14}
OUT=backups
mkdir -p logs "$OUT"
log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> logs/backup.log; }
# One run at a time (a second API worker, or a manual run during the scheduled one).
if ! mkdir "$OUT/.lock" 2>/dev/null; then
  log "skipped: another backup is running ($OUT/.lock)"
  exit 0
fi
trap 'rmdir "$OUT/.lock"' EXIT

folder=$(.venv/bin/python scripts/backup_db.py backup --out "$OUT" 2>>logs/backup.log | sed -n 's/^backed up .* to //p')
if [ -z "$folder" ] || [ ! -d "$folder" ]; then
  log "FAILED: the backup did not complete (see the lines above)"
  exit 1
fi
if ! .venv/bin/python scripts/backup_db.py check "$folder" >> logs/backup.log 2>&1; then
  log "FAILED: $folder did not restore intact"
  exit 2
fi
printf '{"folder": "%s", "at": "%s"}\n' "$folder" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/last_success.json"
log "ok: $folder restores intact"
# Keep the newest $KEEP backups; only folders named <database>-<UTC time> are touched.
ls -1dt "$OUT"/*-20[0-9][0-9][0-1][0-9][0-3][0-9]T[0-9][0-9][0-9][0-9][0-9][0-9]Z 2>/dev/null | tail -n +"$((KEEP + 1))" | while read -r old; do
  rm -rf -- "$old"
  log "removed old backup $old"
done
exit 0
