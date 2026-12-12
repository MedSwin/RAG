"""Operators revoke bearer tokens before they expire (API audit F-16)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, model_validator

from app.api import revocation
from app.api.errors import documented
from app.api.tenant import require_operator
from app.core.config import settings
from app.core.database import get_database

router = APIRouter()


class RevocationRequest(BaseModel):
    sub: Optional[str] = Field(None, min_length=1, max_length=200, description="Revoke every token this user holds now.")
    jti: Optional[str] = Field(None, min_length=1, max_length=200, description="Revoke one token by its ID.")
    expires: Optional[float] = Field(None, description="The token's exp, so the entry can be dropped after it.")
    reason: str = Field(min_length=3, max_length=300)

    @model_validator(mode="after")
    def one_target(self):
        if bool(self.sub) == bool(self.jti):
            raise ValueError("give exactly one of sub or jti")
        return self


@router.post("", status_code=201, responses=documented(409, "Authentication is off, so there are no tokens to revoke."))
async def revoke_token(body: RevocationRequest, http_request: Request):
    """Revoke one token, or every token a user holds now. Operators only; the reason is kept."""
    require_operator(http_request)
    if not settings.ENABLE_AUTH:
        raise HTTPException(status_code=409, detail="Authentication is off, so there are no tokens to revoke")
    revoked_by = str(getattr(http_request.state, "user_id", "") or "local operator")
    return await revocation.revoke(
        get_database(), revoked_by=revoked_by, reason=body.reason, sub=body.sub, jti=body.jti, expires=body.expires
    )
