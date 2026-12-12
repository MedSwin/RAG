#!/usr/bin/env python3
"""Back up and restore the MedSwin database, and prove a backup restores (no mongodump needed).

  .venv/bin/python scripts/backup_db.py backup [--db NAME] [--out backups/] [--exclude chunks ...]
  .venv/bin/python scripts/backup_db.py restore backups/medswin-<time> --db NAME [--replace]
  .venv/bin/python scripts/backup_db.py check backups/medswin-<time>

A backup is a folder with one gzipped file of canonical extended JSON per collection (types and
times survive exactly) and a manifest with each file's document count and SHA-256. The audit chain
is read first; a trace stored in the minute before that whose chain entry was not yet written is
left out (counted in the manifest) and goes in the next backup, so a backup taken while the API runs
does not catch a trace between its two writes. `restore`
refuses to write into a collection that already holds documents unless --replace; --replace
empties each collection before filling it, so if it stops part-way run it again. `check` restores
into a scratch database, compares the counts, runs the audit chain check
(app/medswin/trace_chain.py) on the restored traces, then drops the scratch database: a backup
that has not passed `check` has not been shown to restore.

Backups hold the audit trail and clinical text: keep them where the database itself may be kept.
Nothing is scheduled; how often to run it and how long to keep copies is the operator's choice.
Exit 0 on success, 1 on failure, 2 when `check` finds the restored copy differs or its audit chain
is not intact.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FORMAT = "medswin-backup/1"


def _client(url: Optional[str] = None):
    from pymongo import MongoClient

    from app.core.config import settings

    return MongoClient(url or settings.MONGODB_URL, serverSelectionTimeoutMS=5000, tz_aware=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _in_flight(document: Dict[str, Any], chain_read_at: datetime) -> bool:
    """A trace stored in the minute before the chain was read may still be waiting for its entry."""
    from app.medswin.trace_chain import SETTLE_S, stored_at

    stored = stored_at(document)
    return stored is not None and chain_read_at - timedelta(seconds=SETTLE_S) < stored <= datetime.now(timezone.utc)


def backup(db: Any, out_root: Path, exclude: List[str], now: Optional[datetime] = None) -> Path:
    from bson import json_util

    from app.medswin.trace_chain import COLLECTION as CHAIN

    now = now or datetime.now(timezone.utc)
    folder = out_root / f"{db.name}-{now.strftime('%Y%m%dT%H%M%SZ')}"
    folder.mkdir(parents=True, exist_ok=False)
    options = json_util.JSONOptions(json_mode=json_util.JSONMode.CANONICAL)
    names = sorted(n for n in db.list_collection_names() if n not in exclude and not n.startswith("system."))
    # The chain is read first and in sequence order (its unique index), so the traces read after it
    # can be matched against it. A trace stored just before then whose entry was not written yet is
    # left out: it belongs to the next backup. Every other trace is kept, chained or not, so an
    # unchained one (a crash between the two writes, a record added outside the application or one
    # dated in the future) is still reported by `check`.
    if CHAIN in names:
        names.remove(CHAIN)
        names.insert(0, CHAIN)
    chained: set = set()
    chain_read_at: Optional[datetime] = None
    in_flight = 0
    collections: Dict[str, Dict[str, Any]] = {}
    for name in names:
        path = folder / f"{name}.jsonl.gz"
        count = 0
        order = [("org_id", 1), ("seq", 1)] if name == CHAIN else [("_id", 1)]
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for document in db[name].find({}, sort=order):
                if name == CHAIN:
                    chained.add(document.get("trace_id"))
                elif (
                    name == "traces"
                    and chain_read_at is not None
                    and document.get("trace_id") not in chained
                    and _in_flight(document, chain_read_at)
                ):
                    in_flight += 1
                    continue
                handle.write(json_util.dumps(document, json_options=options) + "\n")
                count += 1
        if name == CHAIN:
            chain_read_at = datetime.now(timezone.utc)
        collections[name] = {"file": path.name, "documents": count, "sha256": _sha256(path)}
    manifest = {
        "format": FORMAT,
        "database": db.name,
        "created": now.isoformat(),
        "chain_read_at": chain_read_at.isoformat() if chain_read_at else None,
        "traces_in_flight_left_out": in_flight,
        "excluded": exclude,
        "collections": collections,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return folder


def read_manifest(folder: Path) -> Dict[str, Any]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise ValueError(f"{folder} is not a {FORMAT} backup")
    for name, entry in manifest["collections"].items():
        if _sha256(folder / entry["file"]) != entry["sha256"]:
            raise ValueError(f"{entry['file']} does not match its SHA-256 in the manifest: the backup was changed or damaged")
    return manifest


def restore(folder: Path, db: Any, replace: bool = False) -> Dict[str, int]:
    from bson import json_util

    manifest = read_manifest(folder)
    occupied = [name for name in manifest["collections"] if db[name].estimated_document_count()]
    if occupied and not replace:
        raise ValueError(f"{db.name} already holds documents in {', '.join(occupied)}; pass --replace to overwrite them")
    restored: Dict[str, int] = {}
    for name, entry in manifest["collections"].items():
        if replace:
            db[name].delete_many({})
        batch: List[Dict[str, Any]] = []
        count = 0
        with gzip.open(folder / entry["file"], "rt", encoding="utf-8") as handle:
            for line in handle:
                batch.append(json_util.loads(line))
                if len(batch) == 1000:
                    db[name].insert_many(batch)
                    count += len(batch)
                    batch = []
        if batch:
            db[name].insert_many(batch)
            count += len(batch)
        restored[name] = count
    return restored


async def _chains(url: Optional[str], name: str, as_of: datetime) -> List[Dict[str, Any]]:
    from motor.motor_asyncio import AsyncIOMotorClient

    from app.core.config import settings
    from app.medswin import trace_chain

    db = AsyncIOMotorClient(url or settings.MONGODB_URL, serverSelectionTimeoutMS=5000)[name]
    orgs = sorted(await db[trace_chain.COLLECTION].distinct("org_id"))
    return [await trace_chain.verify_chain(db, org, as_of=as_of) for org in orgs]


def check(folder: Path, client: Any, url: Optional[str] = None) -> Dict[str, Any]:
    manifest = read_manifest(folder)
    scratch = f"{manifest['database']}_restore_check"
    client.drop_database(scratch)
    try:
        restored = restore(folder, client[scratch])
        expected = {name: entry["documents"] for name, entry in manifest["collections"].items()}
        as_of = datetime.fromisoformat(manifest.get("chain_read_at") or manifest["created"])
        chains = asyncio.run(_chains(url, scratch, as_of))
        return {
            "counts_match": restored == expected,
            "restored": restored,
            "expected": expected,
            "chains": [{"org_id": c["org_id"], "entries": c["entries"], "intact": c["intact"], "pending": len(c["pending"]), "unchained": c["unchained"][:20]} for c in chains],
            "traces_in_flight_left_out": manifest.get("traces_in_flight_left_out", 0),
            "intact": restored == expected and all(c["intact"] for c in chains),
        }
    finally:
        client.drop_database(scratch)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("backup")
    b.add_argument("--db", help="default MONGODB_DATABASE")
    b.add_argument("--out", default=str(ROOT / "backups"))
    b.add_argument("--exclude", nargs="*", default=[], help="collections to leave out (chunks can be re-ingested)")
    r = sub.add_parser("restore")
    r.add_argument("folder")
    r.add_argument("--db", required=True)
    r.add_argument("--replace", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("folder")
    args = ap.parse_args(argv)
    try:
        from app.core.config import settings

        client = _client()
        if args.command == "backup":
            folder = backup(client[args.db or settings.MONGODB_DATABASE], Path(args.out), args.exclude)
            manifest = json.loads((folder / "manifest.json").read_text())
            total = sum(e["documents"] for e in manifest["collections"].values())
            print(f"backed up {total} documents in {len(manifest['collections'])} collections to {folder}")
            print(f"prove it restores: .venv/bin/python scripts/backup_db.py check {folder}")
            return 0
        if args.command == "restore":
            restored = restore(Path(args.folder), client[args.db], replace=args.replace)
            print(f"restored {sum(restored.values())} documents into {args.db}: {restored}")
            return 0
        result = check(Path(args.folder), client)
        print(json.dumps(result, indent=1))
        print("restores intact" if result["intact"] else "RESTORED COPY DIFFERS OR ITS AUDIT CHAIN IS NOT INTACT")
        return 0 if result["intact"] else 2
    except Exception as exc:  # noqa: BLE001
        print(f"{args.command} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
