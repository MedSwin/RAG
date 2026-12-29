"""Bind a request to the authenticated organisation."""

from __future__ import annotations

from fastapi import HTTPException, Request


def fhir_id(value: str) -> str:
    """Return the id tail of a FHIR reference such as Patient/pt-1."""
    text = (value or "").strip()
    if "/" in text:
        return text.rsplit("/", 1)[-1].strip()
    return text


def bind_tenant(request: Request, user_id: str, org_id: str) -> tuple[str, str]:
    """Return the caller identity. A token wins over a different body value."""
    supplied_user = fhir_id(user_id)
    supplied_org = org_id.strip()
    token_user = fhir_id(str(getattr(request.state, "user_id", "") or ""))
    if not token_user:
        return supplied_user, supplied_org
    token_org = str(getattr(request.state, "org_id", "") or "").strip()
    if not token_org:
        raise HTTPException(status_code=403, detail="The token has no organisation")
    if supplied_user and supplied_user != token_user:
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


async def require_care_team(request: Request, patient_id: str | None, org_id: str) -> None:
    """When auth is on, a clinician may read a named patient's chart only if the care team lists them.

    Auth off admits only this machine, so the local operator path stays open. An operator role
    also bypasses the check. A missing membership is 403, not an empty chart.
    """
    if not patient_id:
        return
    from app.core.config import settings

    if not settings.ENABLE_AUTH:
        return
    token_user = str(getattr(request.state, "user_id", "") or "").strip()
    if not token_user:
        return
    roles = {str(role).strip().lower() for role in (getattr(request.state, "roles", []) or [])}
    if "operator" in roles:
        return
    try:
        allowed = await care_team_allows(org_id, token_user, patient_id)
    except Exception:
        raise HTTPException(status_code=503, detail="The care-team list could not be read")
    if not allowed:
        raise HTTPException(status_code=403, detail="This clinician is not on the patient's care team")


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
