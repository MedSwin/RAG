"""Bind a request to the authenticated organisation."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import HTTPException, Request

ACCESS_REASON_HEADER = "x-access-reason"
_MIN_REASON_CHARS = 10


def fhir_id(value: str) -> str:
    """Return the id tail of a FHIR reference such as Patient/pt-1."""
    text = (value or "").strip()
    if "/" in text:
        return text.rsplit("/", 1)[-1].strip()
    return text


def subject_identity(value: str) -> str:
    """The identity an owner is stored and compared under.

    A practitioner keeps the bare id, which is what clinician data has always been stored under, so
    existing traces, sessions and feedback stay readable. Any other FHIR resource type keeps its type,
    so Patient/123 and Practitioner/123 are different owners (API-14). A bare id has no type and is
    returned as it is.
    """
    text = (value or "").strip()
    if "/" not in text:
        return text
    kind, tail = (part.strip() for part in text.rsplit("/", 1))
    if not kind or kind == "Practitioner":
        return tail
    return f"{kind}/{tail}"


def _same_subject(supplied: str, token_subject: str) -> bool:
    """A body user id matches the token. A bare body id is compared by its id only, as before."""
    if "/" not in supplied:
        return fhir_id(supplied) == fhir_id(token_subject)
    return subject_identity(supplied) == subject_identity(token_subject)


def bind_tenant(request: Request, user_id: str, org_id: str) -> tuple[str, str]:
    """Return the caller identity. A token wins over a different body value."""
    supplied_user = (user_id or "").strip()
    supplied_org = org_id.strip()
    token_subject = str(getattr(request.state, "user_id", "") or "").strip()
    if not token_subject:
        return subject_identity(supplied_user), supplied_org
    token_user = subject_identity(token_subject)
    if not token_user:
        raise HTTPException(status_code=403, detail="The token subject has no user id")
    token_org = str(getattr(request.state, "org_id", "") or "").strip()
    if not token_org:
        raise HTTPException(status_code=403, detail="The token has no organisation")
    if supplied_user and not _same_subject(supplied_user, token_subject):
        raise HTTPException(status_code=403, detail="The token subject does not match the request user")
    if supplied_org and supplied_org != token_org:
        raise HTTPException(status_code=403, detail="The token organisation does not match the request organisation")
    return token_user, token_org


def bind_org(request: Request, org_id: str) -> str:
    """Return the organisation for a read or write. A mismatch returns 403."""
    token_user = str(getattr(request.state, "user_id", "") or "").strip()
    _, bound_org = bind_tenant(request, token_user or "anonymous", org_id)
    return bound_org


async def care_team_allows(org_id: str, user_id: str, patient_id: str) -> bool:
    from app.repositories.care_team import CareTeamRepository

    return await CareTeamRepository().is_member(org_id, user_id, patient_id)


async def record_access_override(entry: dict) -> None:
    from app.repositories.access_overrides import AccessOverrideRepository

    await AccessOverrideRepository().add(entry)


def given_reason(request: Request) -> str:
    """The reason an operator supplied for opening a chart, or "" when it is missing or too short."""
    reason = str(request.headers.get(ACCESS_REASON_HEADER) or "").strip()[:500]
    return reason if len(reason) >= _MIN_REASON_CHARS else ""


async def require_access_reason(request: Request, org_id: str, user_id: str, patient_id: str) -> None:
    """Record why an operator is opening a chart. The chart stays closed if nothing can be recorded."""
    reason = given_reason(request)
    if not reason:
        raise HTTPException(
            status_code=403,
            detail=(
                "An operator outside the patient's care team must give a reason of at least "
                f"{_MIN_REASON_CHARS} characters in the X-Access-Reason header"
            ),
        )
    entry = {
        "org_id": org_id,
        "user_id": user_id,
        "patient_id": patient_id,
        "reason": reason,
        "method": request.method,
        "path": request.url.path,
        "at": datetime.now(timezone.utc),
    }
    try:
        await record_access_override(entry)
    except Exception:
        raise HTTPException(status_code=503, detail="The access reason could not be recorded")


async def require_care_team(request: Request, patient_id: str | None, org_id: str) -> None:
    """When auth is on, a clinician may read a named patient's chart only if the care team lists them.

    Auth off admits only this machine, so the local operator path stays open. An operator outside
    the care team may still read, with a recorded reason. A missing membership is 403, not an
    empty chart.
    """
    if not patient_id:
        return
    from app.core.config import settings

    if not settings.ENABLE_AUTH:
        return
    # The same subject identity that ownership uses, so Practitioner/dr-1 and dr-1 are one clinician (API-07).
    subject = str(getattr(request.state, "user_id", "") or "").strip()
    if not subject:
        return
    token_user = subject_identity(subject)
    if not token_user:
        raise HTTPException(status_code=403, detail="The token subject has no user id")
    try:
        allowed = await care_team_allows(org_id, token_user, patient_id)
    except Exception:
        raise HTTPException(status_code=503, detail="The care-team list could not be read")
    if allowed:
        return
    roles = {str(role).strip().lower() for role in (getattr(request.state, "roles", []) or [])}
    if "operator" not in roles:
        raise HTTPException(status_code=403, detail="This clinician is not on the patient's care team")
    await require_access_reason(request, org_id, token_user, patient_id)


def require_operator(request: Request) -> None:
    """Allow a local caller. A signed caller must hold the operator role.

    A caller without a token reaches here only when auth is off, and the auth middleware then
    admits only this machine, so "no token" means a local operator."""
    token_user = str(getattr(request.state, "user_id", "") or "").strip()
    if not token_user:
        return
    roles = getattr(request.state, "roles", []) or []
    held = {str(role).strip().lower() for role in roles}
    if "operator" not in held:
        raise HTTPException(status_code=403, detail="An operator role is required")


def bind_body_org(request: Request, body):
    """Return the body with the token organisation. A mismatch returns 403."""
    org_id = bind_org(request, str(body.org_id))
    if org_id == body.org_id:
        return body
    return body.model_copy(update={"org_id": org_id})


def require_operator_in_cloud(request: Request) -> None:
    """In cloud mode, free-text embedding and file preprocessing are operator tools."""
    from app.core.config import settings

    if settings.CLOUD_MODE:
        require_operator(request)
