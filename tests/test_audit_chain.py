"""Stored audit traces are chained per organisation, so an altered, deleted or unchained one shows."""

import asyncio
import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

import bson
import pytest
from pymongo.errors import DuplicateKeyError

from app.medswin import trace_chain
from app.models.medswin import AuditTrace
from app.repositories.traces import TraceRepository

ROOT = Path(__file__).resolve().parents[1]


def _match(doc, query):
    for key, want in query.items():
        have = doc.get(key)
        if isinstance(want, dict) and "$gte" in want:
            if have is None or have < want["$gte"]:
                return False
        elif have != want:
            return False
    return True


class _Cursor:
    def __init__(self, docs):
        self.docs = docs

    def sort(self, key, direction=1):
        self.docs = sorted(self.docs, key=lambda d: d[key], reverse=direction < 0)
        return self

    async def to_list(self, length=None):
        return list(self.docs)


class _Collection:
    def __init__(self, unique=()):
        self.docs = []
        self.unique = unique

    async def create_index(self, *args, **kwargs):
        return None

    async def insert_one(self, doc):
        for fields in self.unique:
            if any(all(d.get(f) == doc.get(f) for f in fields) for d in self.docs):
                raise DuplicateKeyError("duplicate")
        self.docs.append(bson.decode(bson.encode(doc)))  # as Mongo keeps it: milliseconds, naive UTC
        doc["_id"] = len(self.docs)

        class _R:
            inserted_id = len(self.docs)

        return _R()

    async def find_one(self, query, sort=None):
        found = [d for d in self.docs if _match(d, query)]
        if sort:
            key, direction = sort[0]
            found.sort(key=lambda d: d[key], reverse=direction < 0)
        return dict(found[0]) if found else None

    def find(self, query, projection=None):
        return _Cursor([dict(d) for d in self.docs if _match(d, query)])

    async def distinct(self, key):
        return list({d[key] for d in self.docs})


def _db():
    return {"traces": _Collection(), trace_chain.COLLECTION: _Collection(unique=(("org_id", "seq"), ("trace_id",)))}


def _trace(i, org="org-a"):
    return AuditTrace(
        trace_id=f"t{i}",
        session_id="s1",
        user_id="dr-chen",
        org_id=org,
        query=f"question {i}",
        created_at=datetime(2026, 12, 12, 9, 0, i, 123456, tzinfo=timezone.utc),
    )


def _store(db, traces):
    repo = TraceRepository()
    repo._db = db
    return [asyncio.run(repo.create(t, t.org_id)) for t in traces]


def test_each_stored_trace_extends_its_organisations_chain_and_verifies():
    db = _db()
    results = _store(db, [_trace(1), _trace(2), _trace(3, org="org-b"), _trace(4)])
    assert all(r["chained"] for r in results)
    report = asyncio.run(trace_chain.verify_chain(db, "org-a"))
    assert report["intact"] and report["entries"] == 3 and report["head_sha256"]
    assert [e["seq"] for e in db[trace_chain.COLLECTION].docs if e["org_id"] == "org-b"] == [0]
    assert asyncio.run(trace_chain.verify_chain(db, "org-b"))["intact"]


def test_an_altered_a_deleted_and_an_unchained_trace_are_each_reported():
    db = _db()
    _store(db, [_trace(1), _trace(2), _trace(3)])
    db["traces"].docs[0]["final_answer"] = "edited afterwards"
    del db["traces"].docs[1]
    late = _trace(9).model_dump()
    late["created_at"] = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(seconds=5)
    db["traces"].docs.append(late)
    report = asyncio.run(trace_chain.verify_chain(db, "org-a"))
    assert not report["intact"]
    assert report["altered"] == ["t1"] and report["missing"] == ["t2"] and report["unchained"] == ["t9"]


def test_an_edited_or_removed_chain_entry_breaks_the_chain():
    db = _db()
    _store(db, [_trace(1), _trace(2), _trace(3)])
    chain = db[trace_chain.COLLECTION].docs
    chain[1]["record_sha256"] = "0" * 64
    report = asyncio.run(trace_chain.verify_chain(db, "org-a"))
    assert any("entry hash" in b["problem"] for b in report["broken"])
    db = _db()
    _store(db, [_trace(1), _trace(2), _trace(3)])
    del db[trace_chain.COLLECTION].docs[1]
    problems = [b["problem"] for b in asyncio.run(trace_chain.verify_chain(db, "org-a"))["broken"]]
    assert any("sequence" in p for p in problems) and any("link" in p for p in problems)


def test_a_racing_writer_retries_on_the_next_sequence_number():
    db = _db()
    chain = db[trace_chain.COLLECTION]
    real_find_one = chain.find_one
    calls = {"n": 0}

    async def stale_head(query, sort=None):
        calls["n"] += 1
        if calls["n"] == 1:  # this writer read the head before another writer's entry landed
            return None
        return await real_find_one(query, sort=sort)

    asyncio.run(trace_chain.append(db, "org-a", "t1", "a" * 64))
    chain.find_one = stale_head
    entry = asyncio.run(trace_chain.append(db, "org-a", "t2", "b" * 64))
    assert entry["seq"] == 1 and calls["n"] == 2


def test_a_chain_failure_keeps_the_trace_and_reports_it(monkeypatch):
    db = _db()

    async def down(*args, **kwargs):
        raise RuntimeError("chain store down")

    monkeypatch.setattr(trace_chain, "append", down)
    result = _store(db, [_trace(1)])[0]
    assert result["chained"] is False and len(db["traces"].docs) == 1


def test_stored_traces_cannot_be_updated():
    assert not hasattr(TraceRepository, "update")


def test_the_check_script_exits_2_on_tampering():
    spec = importlib.util.spec_from_file_location("verify_audit_chain", ROOT / "scripts" / "verify_audit_chain.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    db = _db()
    _store(db, [_trace(1), _trace(2)])
    assert script.main([], db=db) == 0
    db["traces"].docs[1]["final_answer"] = "edited"
    assert script.main(["--org", "org-a"], db=db) == 2


@pytest.mark.parametrize("field", ["created_at"])
def test_the_digest_matches_what_the_database_hands_back(field):
    trace = _trace(1).model_dump()
    as_read = dict(trace)
    as_read[field] = trace[field].replace(microsecond=123000, tzinfo=None)  # BSON keeps milliseconds, naive UTC
    as_read["_id"] = "object-id"
    assert trace_chain.record_digest(trace) == trace_chain.record_digest(as_read)


def test_a_trace_stored_moments_ago_without_its_entry_is_pending_not_unchained():
    """The entry follows the trace within milliseconds; a check run between them must not cry tampering."""
    from bson import ObjectId

    db = _db()
    repo = TraceRepository()
    repo._db = db
    asyncio.run(repo.create(_trace(0), "org-a"))
    now = datetime.now(timezone.utc)
    for name, age in (("just-stored", 5), ("long-stored", 600)):
        db["traces"].docs.append({"_id": ObjectId.from_datetime(now - timedelta(seconds=age)), "trace_id": name, "org_id": "org-a", "created_at": datetime.now(timezone.utc).replace(tzinfo=None)})
    report = asyncio.run(trace_chain.verify_chain(db, "org-a", as_of=now))
    assert report["pending"] == ["just-stored"] and report["unchained"] == ["long-stored"] and not report["intact"]
    db["traces"].docs.pop()
    report = asyncio.run(trace_chain.verify_chain(db, "org-a", as_of=now))
    assert report["intact"] and report["pending"] == ["just-stored"]


def test_a_trace_dated_after_the_check_is_unchained_not_skipped():
    from bson import ObjectId

    db = _db()
    repo = TraceRepository()
    repo._db = db
    asyncio.run(repo.create(_trace(0), "org-a"))
    db["traces"].docs.append({"_id": ObjectId.from_datetime(datetime(2099, 1, 1, tzinfo=timezone.utc)), "trace_id": "future", "org_id": "org-a", "created_at": datetime.now(timezone.utc).replace(tzinfo=None)})
    report = asyncio.run(trace_chain.verify_chain(db, "org-a"))
    assert report["unchained"] == ["future"] and not report["intact"]
