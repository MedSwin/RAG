"""Bearer token revocation (API audit F-16).

A token lives at most seven days (verify_hs256 refuses a longer one). An operator can end one
sooner, within the operator's own organisation: one token by its `jti`, or every token a user of
that organisation holds that was issued up to now (by `sub`, compared with `iat`; a token without
`iat` counts as issued before). Revocations are kept in MongoDB (`token_revocations`) and in
memory, so the check adds nothing to a request.

The list fails closed. Until it has been read from the database once, the auth middleware answers
503 rather than honour a token that may have been revoked; it tries to read the list again at most
every RELOAD_INTERVAL_S seconds, so the API recovers on its own when the database comes back.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

COLLECTION = "token_revocations"
RELOAD_INTERVAL_S = 10.0
ANY_ORG = "*"  # entries written before revocations were scoped to an organisation
_BY_SUBJECT: Dict[Tuple[str, str], float] = {}
_BY_JTI: Dict[Tuple[str, str], float] = {}
_state = {"loaded": False, "last_try": 0.0}


def _org_of(claims: Dict[str, Any]) -> str:
    org = claims.get("org_id") if claims.get("org_id") is not None else claims.get("org")
    return str(org or "").strip()


def is_loaded() -> bool:
    return bool(_state["loaded"])


def is_revoked(claims: Dict[str, Any]) -> bool:
    org = _org_of(claims)
    jti = str(claims.get("jti") or "").strip()
    if jti and ((org, jti) in _BY_JTI or (ANY_ORG, jti) in _BY_JTI):
        return True
    sub = str(claims.get("sub") or "").strip()
    found = [_BY_SUBJECT[key] for key in ((org, sub), (ANY_ORG, sub)) if key in _BY_SUBJECT]
    if not found:
        return False
    issued = claims.get("iat")
    if isinstance(issued, bool) or not isinstance(issued, (int, float)):
        return True
    return float(issued) <= max(found)


def _remember(entry: Dict[str, Any]) -> None:
    org = str(entry.get("org_id") or "").strip() or ANY_ORG
    if entry.get("kind") == "subject":
        key = (org, str(entry["sub"]).strip())
        _BY_SUBJECT[key] = max(_BY_SUBJECT.get(key, 0.0), float(entry["before"]))
    elif entry.get("kind") == "token":
        _BY_JTI[(org, str(entry["jti"]).strip())] = float(entry.get("expires") or time.time() + 7 * 24 * 3600)


async def load(db) -> int:
    """Read every stored revocation into memory; drop token entries that have expired anyway."""
    now = time.time()
    _state["last_try"] = now
    entries = []
    async for entry in db[COLLECTION].find({}, {"_id": 0}):
        if entry.get("kind") == "token" and float(entry.get("expires") or now + 1) <= now:
            continue
        entries.append(entry)
    for entry in entries:  # only once the whole list has been read
        _remember(entry)
    _state["loaded"] = True
    return len(entries)


async def ensure_loaded(get_db) -> bool:
    """Read the list if it has not been read yet, at most every RELOAD_INTERVAL_S seconds."""
    if _state["loaded"]:
        return True
    if time.time() - float(_state["last_try"]) < RELOAD_INTERVAL_S:
        return False
    try:
        held = await load(get_db())
        logger.info("Token revocation list read: %d in force", held)
    except Exception as exc:  # noqa: BLE001
        _state["last_try"] = time.time()
        logger.error("Token revocation list unreadable (%s); bearer tokens are refused until it is read", type(exc).__name__)
    return bool(_state["loaded"])


async def revoke(
    db,
    *,
    org_id: str,
    revoked_by: str,
    reason: str,
    sub: Optional[str] = None,
    jti: Optional[str] = None,
    expires: Optional[float] = None,
) -> Dict[str, Any]:
    sub = (sub or "").strip() or None
    jti = (jti or "").strip() or None
    org_id = (org_id or "").strip()
    if bool(sub) == bool(jti):
        raise ValueError("give exactly one of sub or jti")
    if not org_id:
        raise ValueError("a revocation needs the operator's organisation")
    entry: Dict[str, Any] = {
        "kind": "subject" if sub else "token",
        "org_id": org_id,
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
    logger.warning("Token revocation (%s) in %s by %s: %s", entry["kind"], org_id, revoked_by, reason)
    return {k: v for k, v in entry.items() if k != "_id"}


def clear(loaded: bool = True) -> None:
    """For tests: an empty list, read (or not yet read, with loaded=False)."""
    _BY_SUBJECT.clear()
    _BY_JTI.clear()
    _state["loaded"] = loaded
    _state["last_try"] = 0.0


__all__ = ["COLLECTION", "clear", "ensure_loaded", "is_loaded", "is_revoked", "load", "revoke"]
