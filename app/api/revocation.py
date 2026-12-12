"""Bearer token revocation (API audit F-16).

A token lives at most seven days (verify_hs256 refuses a longer one). An operator can end one
sooner: one token by its `jti`, or every token a user holds that was issued up to now (by `sub`,
compared with `iat`; a token without `iat` counts as issued before). Revocations are kept in
MongoDB (`token_revocations`) and in memory; startup reads the collection, so they survive a
restart. The check is a dictionary lookup, so it adds nothing to a request.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

COLLECTION = "token_revocations"
_BY_SUBJECT: Dict[str, float] = {}
_BY_JTI: Dict[str, float] = {}


def is_revoked(claims: Dict[str, Any]) -> bool:
    jti = str(claims.get("jti") or "").strip()
    if jti and jti in _BY_JTI:
        return True
    before = _BY_SUBJECT.get(str(claims.get("sub") or "").strip())
    if before is None:
        return False
    issued = claims.get("iat")
    if isinstance(issued, bool) or not isinstance(issued, (int, float)):
        return True
    return float(issued) <= before


def _remember(entry: Dict[str, Any]) -> None:
    if entry.get("kind") == "subject":
        sub = str(entry["sub"])
        _BY_SUBJECT[sub] = max(_BY_SUBJECT.get(sub, 0.0), float(entry["before"]))
    elif entry.get("kind") == "token":
        _BY_JTI[str(entry["jti"])] = float(entry.get("expires") or time.time() + 7 * 24 * 3600)


async def load(db) -> int:
    """Read every stored revocation into memory; drop token entries that have expired anyway."""
    now = time.time()
    count = 0
    async for entry in db[COLLECTION].find({}, {"_id": 0}):
        if entry.get("kind") == "token" and float(entry.get("expires") or now + 1) <= now:
            continue
        _remember(entry)
        count += 1
    return count


async def revoke(db, *, revoked_by: str, reason: str, sub: Optional[str] = None, jti: Optional[str] = None, expires: Optional[float] = None) -> Dict[str, Any]:
    if bool(sub) == bool(jti):
        raise ValueError("give exactly one of sub or jti")
    entry: Dict[str, Any] = {
        "kind": "subject" if sub else "token",
        "revoked_by": revoked_by,
        "reason": reason,
        "at": datetime.now(timezone.utc),
    }
    if sub:
        entry.update({"sub": sub, "before": time.time()})
    else:
        entry.update({"jti": jti, "expires": float(expires) if expires else time.time() + 7 * 24 * 3600})
    await db[COLLECTION].insert_one(dict(entry))
    _remember(entry)
    logger.warning("Token revocation (%s) by %s: %s", entry["kind"], revoked_by, reason)
    return {k: v for k, v in entry.items() if k != "_id"}


def clear() -> None:
    """For tests."""
    _BY_SUBJECT.clear()
    _BY_JTI.clear()


__all__ = ["COLLECTION", "clear", "is_revoked", "load", "revoke"]
