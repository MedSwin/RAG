"""REL-02: Mongo clients set socket and server-selection timeouts, and a stalled trace write is bounded."""

import asyncio
import types

from app.core import database
from app.medswin import orchestrator as orchestrator_module


def test_both_mongo_clients_get_socket_and_server_selection_timeouts(monkeypatch):
    seen = []

    class _Admin:
        async def command(self, *_args, **_kwargs):
            return {"ok": 1}

    class _FakeClient:
        def __init__(self, url, **options):
            seen.append(options)
            self.admin = _Admin()

        def close(self):
            pass

    async def _no_indexes():
        return None

    monkeypatch.setattr(database, "AsyncIOMotorClient", _FakeClient)
    monkeypatch.setattr(database, "MongoClient", _FakeClient)
    monkeypatch.setattr(database, "create_collections_and_indexes", _no_indexes)
    asyncio.run(database.init_database())

    assert len(seen) == 2
    for options in seen:
        assert 0 < options["serverSelectionTimeoutMS"] <= 10_000
        assert 0 < options["socketTimeoutMS"] <= 60_000
        assert 0 < options["connectTimeoutMS"] <= 10_000
    database.client = None
    database.sync_client = None


def test_a_hung_trace_write_is_abandoned_and_flagged(monkeypatch):
    monkeypatch.setattr(orchestrator_module, "TRACE_WRITE_TIMEOUT_S", 0.05)

    class _HungRepo:
        async def create(self, trace, org_id):
            await asyncio.Event().wait()  # never returns, like a Mongo stall

    fake_self = types.SimpleNamespace(trace_repo=_HungRepo())
    degraded = {}
    trace = types.SimpleNamespace(release=None)

    async def scenario():
        await asyncio.wait_for(
            orchestrator_module.MedSwinOrchestrator._persist_trace(fake_self, trace, "org-a", degraded), 3
        )

    asyncio.run(scenario())
    assert degraded == {"trace": True}
