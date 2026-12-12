#!/usr/bin/env python3
"""Check that stored audit traces are as they were written (app/medswin/trace_chain.py).

Usage: .venv/bin/python scripts/verify_audit_chain.py [--org ORG ...] [--db NAME] [--json]

Without --org it checks every organisation that has a chain. For each it prints the number of
entries, the head hash (keep it outside the database to detect a rebuilt chain) and any altered,
missing, unchained or broken entries. A trace stored in the last minute without its entry yet is
listed as pending and does not fail the check; if it is still there on the next run it is unchained.

Exit 0 when every chain is intact, 2 when one is not, 1 when the check could not run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.medswin import trace_chain  # noqa: E402


async def run(db: Any, orgs: Optional[List[str]]) -> List[dict]:
    if not orgs:
        orgs = sorted(await db[trace_chain.COLLECTION].distinct("org_id"))
    return [await trace_chain.verify_chain(db, org) for org in orgs]


def main(argv: Optional[List[str]] = None, db: Any = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", action="append", help="organisation to check (repeatable); default every chained one")
    ap.add_argument("--db", help="database name; default MONGODB_DATABASE")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        if db is None:
            from motor.motor_asyncio import AsyncIOMotorClient

            from app.core.config import settings

            db = AsyncIOMotorClient(settings.MONGODB_URL, serverSelectionTimeoutMS=5000)[args.db or settings.MONGODB_DATABASE]
        reports = asyncio.run(run(db, args.org))
    except Exception as exc:  # noqa: BLE001
        print(f"could not check the audit chain: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(reports, indent=1, default=str))
    else:
        if not reports:
            print("no audit chain entries yet")
        for report in reports:
            print(trace_chain.summarise(report))
    return 0 if all(r["intact"] for r in reports) else 2


if __name__ == "__main__":
    raise SystemExit(main())
