"""A hash chain over each organisation's stored audit traces, so an altered or deleted record shows.

Traces are written once and never updated. When one is stored, an entry is appended to the
`trace_chain` collection: the SHA-256 of the trace exactly as the database holds it, the previous
entry's hash and the entry's own hash over both. `verify_chain` walks an organisation's chain and
reports:

- altered: the stored trace no longer hashes to what was recorded when it was written;
- missing: a chained trace is no longer in the database;
- broken: an entry's own hash, its link to the previous entry or its sequence number is wrong
  (an entry was edited, removed or inserted);
- unchained: a trace stored after the chain began has no entry (a crash between the two writes,
  or a record added outside the application);
- pending: a trace stored less than SETTLE_S seconds before the check with no entry yet. Its entry
  is written milliseconds after it, so it is reported but does not make the chain not intact; a
  later check lists it as unchained if its entry never arrives.

The chain shows that records changed; it does not stop someone with database write access from
rebuilding it. The head hash printed by `scripts/verify_audit_chain.py` can be kept outside the
database (a ticket or a signed note) to close that gap.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import bson
from bson import ObjectId

COLLECTION = "trace_chain"
GENESIS = "0" * 64
_RETRIES = 5
SETTLE_S = 60


def stored_at(document: Dict[str, Any]) -> Optional[datetime]:
    """When MongoDB stored a document (its ObjectId time, to the second), or None for another _id."""
    oid = document.get("_id")
    return oid.generation_time if isinstance(oid, ObjectId) else None


def record_digest(document: Dict[str, Any]) -> str:
    """SHA-256 of a trace as the database stores it: BSON round trip, no `_id`, sorted keys."""
    stored = bson.decode(bson.encode({k: v for k, v in document.items() if k != "_id"}))
    body = json.dumps(stored, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def entry_digest(org_id: str, seq: int, trace_id: str, record_sha256: str, prev_sha256: str) -> str:
    return hashlib.sha256(f"{org_id}|{seq}|{trace_id}|{record_sha256}|{prev_sha256}".encode("utf-8")).hexdigest()


async def create_indexes(db: Any) -> None:
    await db[COLLECTION].create_index([("org_id", 1), ("seq", 1)], unique=True)
    await db[COLLECTION].create_index("trace_id", unique=True)


async def append(db: Any, org_id: str, trace_id: str, record_sha256: str) -> Dict[str, Any]:
    """Add one entry at the head of the organisation's chain.

    Two writers that read the same head race on the unique (org_id, seq) index; the loser reads
    the new head and tries again, so the chain stays linear across processes.
    """
    from pymongo.errors import DuplicateKeyError

    chain = db[COLLECTION]
    for _ in range(_RETRIES):
        head = await chain.find_one({"org_id": org_id}, sort=[("seq", -1)])
        seq = (head["seq"] + 1) if head else 0
        prev = head["entry_sha256"] if head else GENESIS
        entry = {
            "org_id": org_id,
            "seq": seq,
            "trace_id": trace_id,
            "record_sha256": record_sha256,
            "prev_sha256": prev,
            "entry_sha256": entry_digest(org_id, seq, trace_id, record_sha256, prev),
            "at": datetime.now(timezone.utc),
        }
        try:
            await chain.insert_one(dict(entry))
            return entry
        except DuplicateKeyError:
            continue
    raise RuntimeError(f"could not append trace {trace_id} to the audit chain after {_RETRIES} tries")


async def verify_chain(db: Any, org_id: str, as_of: Optional[datetime] = None) -> Dict[str, Any]:
    """Walk one organisation's chain and compare it with the stored traces.

    as_of is the moment being checked: now for a live database, the moment a backup read the chain
    for a restored copy. A trace with no entry stored up to SETTLE_S before it is pending rather
    than unchained; one dated after it is unchained.
    """
    as_of = as_of or datetime.now(timezone.utc)
    settled = as_of - timedelta(seconds=SETTLE_S)
    entries: List[Dict[str, Any]] = await db[COLLECTION].find({"org_id": org_id}).sort("seq", 1).to_list(length=None)
    broken: List[Dict[str, Any]] = []
    altered: List[str] = []
    missing: List[str] = []
    prev = GENESIS
    for index, entry in enumerate(entries):
        expected = entry_digest(org_id, entry["seq"], entry["trace_id"], entry["record_sha256"], entry["prev_sha256"])
        if entry["seq"] != index:
            broken.append({"seq": entry["seq"], "problem": f"sequence number {entry['seq']} where {index} was expected"})
        if entry["prev_sha256"] != prev:
            broken.append({"seq": entry["seq"], "problem": "does not link to the previous entry"})
        if entry["entry_sha256"] != expected:
            broken.append({"seq": entry["seq"], "problem": "entry hash does not match its contents"})
        prev = entry["entry_sha256"]
        trace = await db["traces"].find_one({"trace_id": entry["trace_id"], "org_id": org_id})
        if trace is None:
            missing.append(entry["trace_id"])
        elif record_digest(trace) != entry["record_sha256"]:
            altered.append(entry["trace_id"])
    unchained: List[str] = []
    pending: List[str] = []
    if entries:
        chained = {entry["trace_id"] for entry in entries}
        since = entries[0]["at"]
        cursor = db["traces"].find({"org_id": org_id, "created_at": {"$gte": since}}, {"trace_id": 1})
        for trace in await cursor.to_list(length=None):
            if trace["trace_id"] in chained:
                continue
            stored = stored_at(trace)
            # Only a trace stored in the last SETTLE_S seconds may still be waiting for its entry; one
            # dated after the moment checked is not in flight, it is suspect.
            (pending if stored is not None and settled < stored <= as_of else unchained).append(trace["trace_id"])
    return {
        "org_id": org_id,
        "entries": len(entries),
        "head_sha256": prev if entries else None,
        "intact": not (broken or altered or missing or unchained),
        "broken": broken,
        "altered": altered,
        "missing": missing,
        "unchained": unchained,
        "pending": pending,
    }


def summarise(report: Dict[str, Any]) -> str:
    lines = [f"organisation {report['org_id']}: {report['entries']} entries, head {report['head_sha256'] or '-'}"]
    for name in ("broken", "altered", "missing", "unchained", "pending"):
        for item in report[name][:20]:
            lines.append(f"  {name:9} {item}")
        if len(report[name]) > 20:
            lines.append(f"  {name:9} ... and {len(report[name]) - 20} more")
    lines.append("  intact" if report["intact"] else "  NOT INTACT")
    return "\n".join(lines)

