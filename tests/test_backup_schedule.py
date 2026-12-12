"""The API runs the backup script once a day: only when the last proven backup is stale."""

import asyncio
import json
from datetime import datetime, timedelta, timezone

from app.core import backup_schedule


def test_a_backup_is_due_when_none_succeeded_or_the_last_is_stale(tmp_path):
    status = tmp_path / "last_success.json"
    now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    assert backup_schedule.due(status, 24, now)
    status.write_text(json.dumps({"at": "2026-12-12T02:30:00Z"}))
    assert not backup_schedule.due(status, 24, now)
    assert backup_schedule.due(status, 24, now + timedelta(hours=15))
    status.write_text("not json")
    assert backup_schedule.due(status, 24, now)


def test_the_script_runs_only_when_due_and_its_exit_code_is_returned(tmp_path):
    status = tmp_path / "last_success.json"
    marker = tmp_path / "ran"
    script = tmp_path / "backup.sh"
    script.write_text(f'echo x >> "{marker}"\nprintf \'{{"at": "%s"}}\' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "{status}"\nexit 0\n')
    assert asyncio.run(backup_schedule.run_if_due(status, script, 24)) == 0
    assert asyncio.run(backup_schedule.run_if_due(status, script, 24)) is None
    assert marker.read_text().count("x") == 1
    failing = tmp_path / "fail.sh"
    failing.write_text("exit 2\n")
    assert asyncio.run(backup_schedule.run_if_due(tmp_path / "none.json", failing, 24)) == 2
