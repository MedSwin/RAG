"""Run the database backup once a day from the API process (scripts/nightly_backup.sh).

A launchd job cannot read a project kept in ~/Downloads, ~/Desktop or ~/Documents without Full Disk
Access for its shell; the API already runs with access, and the database only changes while the API
runs. Opt in with BACKUP_DAILY=true. The script itself takes a lock, proves the copy restores, prunes
old copies and writes the status file that /metrics reports.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
CHECK_EVERY_S = 900
RETRY_AFTER_FAILURE_S = 3600


def due(status_file: Path, every_hours: float, now: Optional[datetime] = None) -> bool:
    """True when no backup has been proven to restore within the last every_hours."""
    now = now or datetime.now(timezone.utc)
    try:
        at = datetime.fromisoformat(json.loads(status_file.read_text(encoding="utf-8"))["at"].replace("Z", "+00:00"))
    except Exception:  # noqa: BLE001 - none yet, or unreadable: back up
        return True
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    return now - at >= timedelta(hours=every_hours)


async def run_if_due(status_file: Path, script: Path, every_hours: float) -> Optional[int]:
    """Run the backup script when one is due; return its exit code, or None when none was due."""
    if not due(status_file, every_hours):
        return None
    proc = await asyncio.create_subprocess_exec(
        "/bin/bash", str(script), cwd=str(ROOT),
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    code = await proc.wait()
    if code == 0:
        logger.info("Daily backup done and proven to restore")
    else:
        logger.error("Daily backup failed with exit %s; see logs/backup.log", code)
    return code


async def run_daily(status_file: Path, every_hours: float, script: Path = ROOT / "scripts" / "nightly_backup.sh") -> None:
    """Check every 15 minutes; back up when the last proven backup is older than every_hours.

    After a failed run it waits an hour before trying again, or a full period when the backup was
    made but did not restore intact (that needs a person; the stale metric shows it).
    """
    while True:
        try:
            code = await run_if_due(status_file, script, every_hours)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - never let the schedule end the API
            logger.error("Daily backup could not start: %s", type(exc).__name__)
            code = 1
        if code == 2:
            await asyncio.sleep(every_hours * 3600)
        elif code:
            await asyncio.sleep(RETRY_AFTER_FAILURE_S)
        else:
            await asyncio.sleep(CHECK_EVERY_S)
