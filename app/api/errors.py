"""One error format for the API: RFC 9457 problem details (API audit F-13, story S-api-5).

Every 4xx and 5xx response is `application/problem+json` with `type`, `title`, `status`, `detail`
and `request_id`. The same request ID is sent in the `x-request-id` header of every response, so a
clinician's error report can be matched to the server log. Validation errors add `errors`, a list
of {type, loc, msg} without the submitted values (F-07).
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from http import HTTPStatus
from typing import Any, Dict, Mapping, Optional

from fastapi import Request
from pydantic import BaseModel, Field
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

PROBLEM_JSON = "application/problem+json"
_INCOMING_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class Problem(BaseModel):
    """RFC 9457 problem details, as every MedSwin error response carries them."""

    type: str = Field("about:blank", description="A URI for the problem type; about:blank means the status says it all.")
    title: str = Field(..., description="The HTTP status phrase.")
    status: int
    detail: str = Field(..., description="A sentence for the caller. Never repeats submitted text.")
    request_id: Optional[str] = Field(None, description="Also sent as the x-request-id header; quote it when reporting a problem.")
    errors: Optional[list] = Field(None, description="On 422 only: type, loc and msg for each invalid field.")


def _documented(description: str, **extra: Any) -> Dict[str, Any]:
    # FastAPI writes the model under application/json; the spec builder in app.main moves it to
    # application/problem+json, the media type these responses are sent with.
    return {"model": Problem, "description": description, **extra}


def documented(status: int, description: str, **extra: Any) -> Dict[int, Dict[str, Any]]:
    """A route-specific error response for the spec."""
    return {status: _documented(description, **extra)}


# Documented on every route (API audit F-15). Route-specific codes (409, 429, 503) are added where raised.
ERROR_RESPONSES: Dict[int | str, Dict[str, Any]] = {
    401: _documented("No valid bearer token (auth on)."),
    403: _documented("Role or organisation not allowed, or a remote caller while auth is off."),
    404: _documented("No such resource, or not visible to this organisation."),
    413: _documented("The request body is larger than the route accepts."),
    422: _documented("The request was not valid; `errors` lists the fields."),
    500: _documented("The server failed; the log has the request ID."),
    503: _documented("A dependency is unavailable (with auth on, this includes an unreadable token revocation list); Retry-After says when to try again."),
}


def _title(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Client Closed Request" if status == 499 else "Error"


def problem_body(status: int, detail: str, request_id: Optional[str], **extra: Any) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "type": "about:blank",
        "title": _title(status),
        "status": status,
        "detail": detail,
        "request_id": request_id,
    }
    body.update(extra)
    return body


def request_id_of(scope_or_request: Any) -> Optional[str]:
    scope = getattr(scope_or_request, "scope", scope_or_request)
    state = scope.get("state") if isinstance(scope, Mapping) else None
    return state.get("request_id") if isinstance(state, Mapping) else None


def problem(
    request: Any,
    status: int,
    detail: str,
    *,
    headers: Optional[Mapping[str, str]] = None,
    **extra: Any,
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=problem_body(status, detail, request_id_of(request), **extra),
        media_type=PROBLEM_JSON,
        headers=dict(headers or {}),
    )


def problem_bytes(scope: Mapping[str, Any], status: int, detail: str) -> bytes:
    """The body for middleware that answers before routing."""
    return json.dumps(problem_body(status, detail, request_id_of(scope))).encode()


def _detail_text(detail: Any, status: int) -> str:
    if isinstance(detail, str) and detail:
        return detail
    if detail is None or detail == "":
        return _title(status)
    return json.dumps(detail, default=str)[:500]


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    return problem(request, exc.status_code, _detail_text(exc.detail, exc.status_code), headers=exc.headers)


def _safe_errors(errors: Any) -> list:
    return [{"type": e.get("type"), "loc": list(e.get("loc", ())), "msg": e.get("msg")} for e in errors]


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = _safe_errors(exc.errors())
    first = errors[0] if errors else {}
    where = ".".join(str(part) for part in first.get("loc", []) if part != "body")
    detail = "The request was not valid"
    if first:
        detail += f": {where + ': ' if where else ''}{first.get('msg')}"
    return problem(request, 422, detail, errors=errors)


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception (request %s): %s", request_id_of(request), exc, exc_info=exc)
    return problem(request, 500, "Internal server error")


class RequestIdMiddleware:
    """Give every request an ID: the caller's x-request-id when well formed, else a new one."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = next((v.decode("latin-1") for k, v in scope.get("headers", []) if k == b"x-request-id"), "")
        request_id = incoming if _INCOMING_ID.match(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"x-request-id"]
                message = {**message, "headers": headers + [(b"x-request-id", request_id.encode())]}
            await send(message)

        await self.app(scope, receive, send_with_id)


__all__ = [
    "ERROR_RESPONSES",
    "documented",
    "PROBLEM_JSON",
    "Problem",
    "RequestIdMiddleware",
    "http_exception_handler",
    "problem",
    "problem_bytes",
    "unhandled_exception_handler",
    "validation_error_handler",
]
