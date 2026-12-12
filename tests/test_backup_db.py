"""A database backup restores exactly: counts match and the audit chain still verifies.

Runs against the local MongoDB in scratch databases, and is skipped when none is reachable.
"""

import asyncio
import gzip
import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("backup_db", ROOT / "scripts" / "backup_db.py")
backup_db = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup_db)
NAME = "medswin_backup_test"


@pytest.fixture
def mongo():
    from pymongo import MongoClient
    from pymongo.errors import PyMongoError

    from app.core.config import settings

    client = MongoClient(settings.MONGODB_URL, serverSelectionTimeoutMS=500)
    try:
        client.admin.command("ping")
    except PyMongoError:
        pytest.skip("no MongoDB reachable")
    for name in (NAME, NAME + "_copy", NAME + "_restore_check"):
        client.drop_database(name)
    yield client
    for name in (NAME, NAME + "_copy", NAME + "_restore_check"):
        client.drop_database(name)


def _seed():
    from motor.motor_asyncio import AsyncIOMotorClient

    from app.core.config import settings
    from app.medswin import trace_chain
    from app.models.medswin import AuditTrace
    from app.repositories.traces import TraceRepository

    async def go():
        db = AsyncIOMotorClient(settings.MONGODB_URL)[NAME]
        await trace_chain.create_indexes(db)
        repo = TraceRepository()
        repo._db = db
        for i in range(4):
            trace = AuditTrace(trace_id=f"bk-{i}", session_id="s", user_id="dr-chen", org_id="org-k", query=f"q {i}", created_at=datetime.now(timezone.utc))
            await repo.create(trace, "org-k")

    asyncio.run(go())


def test_a_backup_restores_with_its_audit_chain_intact(mongo, tmp_path):
    _seed()
    folder = backup_db.backup(mongo[NAME], tmp_path, [])
    result = backup_db.check(folder, mongo)
    assert result["intact"] and result["restored"] == {"trace_chain": 4, "traces": 4}
    assert result["chains"] == [{"org_id": "org-k", "entries": 4, "intact": True, "pending": 0}]
    assert backup_db.restore(folder, mongo[NAME + "_copy"]) == {"trace_chain": 4, "traces": 4}
    with pytest.raises(ValueError, match="already holds documents"):
        backup_db.restore(folder, mongo[NAME + "_copy"])


def test_a_damaged_backup_is_refused(mongo, tmp_path):
    _seed()
    folder = backup_db.backup(mongo[NAME], tmp_path, [])
    path = folder / "traces.jsonl.gz"
    text = gzip.open(path, "rt", encoding="utf-8").read().replace('"q 2"', '"q 9"')
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)
    with pytest.raises(ValueError, match="does not match its SHA-256"):
        backup_db.restore(folder, mongo[NAME + "_copy"])


def test_a_backup_holds_what_was_stored_when_it_started(mongo, tmp_path):
    """A trace stored after the backup began, before its chain entry, does not show as unchained."""
    from bson import ObjectId

    _seed()
    started = datetime.now(timezone.utc)
    late = {"_id": ObjectId.from_datetime(started + timedelta(minutes=2)), "trace_id": "bk-late", "org_id": "org-k", "created_at": started}
    mongo[NAME]["traces"].insert_one(late)
    folder = backup_db.backup(mongo[NAME], tmp_path, [], now=started)
    result = backup_db.check(folder, mongo)
    assert result["intact"] and result["restored"]["traces"] == 4
