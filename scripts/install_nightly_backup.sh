#!/usr/bin/env bash
# Schedule scripts/nightly_backup.sh with launchd at 02:30 local time each night (a missed run starts
# when the Mac wakes). --uninstall removes the schedule. The backups stay in backups/.
# macOS blocks launchd jobs from ~/Downloads, ~/Desktop and ~/Documents unless /bin/bash has Full Disk
# Access; for a project kept there, set BACKUP_DAILY=true so the API runs the backup instead.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL=local.medswin.backup
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"
if [ "${1:-}" = "--uninstall" ]; then
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"
  echo "removed $LABEL"
  exit 0
fi
mkdir -p "$HOME/Library/LaunchAgents" "$ROOT/logs"
cat > "$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$ROOT/scripts/nightly_backup.sh</string></array>
  <key>WorkingDirectory</key><string>$ROOT</string>
  <key>StartCalendarInterval</key><dict><key>Hour</key><integer>2</integer><key>Minute</key><integer>30</integer></dict>
  <key>StandardOutPath</key><string>$ROOT/logs/backup.launchd.log</string>
  <key>StandardErrorPath</key><string>$ROOT/logs/backup.launchd.log</string>
</dict>
</plist>
PLIST
launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "scheduled $LABEL at 02:30 nightly ($PLIST)"
echo "run it now:  launchctl kickstart $DOMAIN/$LABEL   then read logs/backup.log"
