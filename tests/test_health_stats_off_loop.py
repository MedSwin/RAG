"""REL-03: storage stats run off the event loop, and /health reuses a brief cache."""

import asyncio
import threading

from app.services import storage as storage_module
from app.services.storage import StorageService


class _Coll:
    def __init__(self, seen):
        self.seen = seen

    def count_documents(self, *_args, **_kwargs):
        self.seen.append(threading.current_thread())
        return 0

    def find_one(self, *_args, **_kwargs):
        self.seen.append(threading.current_thread())
        return None


class _DB(dict):
    pass


def test_storage_stats_counts_run_in_a_worker_thread(monkeypatch):
    seen = []
    db = _DB(chunks=_Coll(seen))
    monkeypatch.setattr(storage_module, "get_sync_database", lambda: db)

    asyncio.run(StorageService().get_storage_stats())

    assert seen, "the counts were never called"
    assert all(thread is not threading.main_thread() for thread in seen)


def test_health_reuses_storage_stats_for_thirty_seconds(monkeypatch):
    import app.main as main_module

    calls = []

    async def fake_stats(self, org_id=None):
        calls.append(org_id)
        return {"index_exists": True, "index_provenance_valid": True}

    monkeypatch.setattr(main_module, "_HEALTH_STATS_CACHE", {"at": 0.0, "value": None})
    monkeypatch.setattr(StorageService, "get_storage_stats", fake_stats)

    async def scenario():
        first = await main_module._cached_health_storage_stats()
        second = await main_module._cached_health_storage_stats()
        return first, second

    first, second = asyncio.run(scenario())
    assert first == second == {"index_exists": True, "index_provenance_valid": True}
    assert len(calls) == 1
