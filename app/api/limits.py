"""Request size limit and PHI-safe validation errors (API audit F-05, F-07).

Before this, a 30 MB JSON body was read, parsed and echoed back in full in a 422, on a Mac that
also runs the 7B, and a 422 for an over-long question repeated the question, PHI included.
"""

from __future__ import annotations

from typing import Tuple

from app.api.errors import PROBLEM_JSON, problem_bytes, validation_error_handler
from app.core.config import settings


def _limit_for(path: str) -> int:
    if path.endswith("/upload-and-chunk"):
        return int(settings.MAX_FILE_SIZE) + 64 * 1024
    return int(settings.MAX_REQUEST_BYTES)


async def _reject(scope, send, limit: int) -> None:
    body = problem_bytes(scope, 413, f"The request body is larger than this route accepts ({limit} bytes).")
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [(b"content-type", PROBLEM_JSON.encode()), (b"content-length", str(len(body)).encode())],
        }
    )
    await send({"type": "http.response.body", "body": body})


class BodySizeLimitMiddleware:
    """Refuse a body over the route's limit with 413 before the app reads it.

    A declared Content-Length is checked up front. A body sent without one (chunked) is buffered up
    to the limit and replayed to the app, so it is refused at the first byte over the limit rather
    than after it has all been read.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") in ("GET", "HEAD", "OPTIONS", "DELETE"):
            await self.app(scope, receive, send)
            return
        limit = _limit_for(scope.get("path", ""))
        headers = dict(scope.get("headers") or [])
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                if int(declared) > limit:
                    await _reject(scope, send, limit)
                    return
            except ValueError:
                await _reject(scope, send, limit)
                return
            await self.app(scope, receive, send)
            return
        messages: List[dict] = []
        total = 0
        while True:
            message = await receive()
            messages.append(message)
            if message["type"] != "http.request":
                break
            total += len(message.get("body", b""))
            if total > limit:
                await _reject(scope, send, limit)
                return
            if not message.get("more_body", False):
                break
        replay = iter(messages)

        async def replayed():
            try:
                return next(replay)
            except StopIteration:
                return await receive()

        await self.app(scope, replayed, send)


__all__: Tuple[str, ...] = ("BodySizeLimitMiddleware", "validation_error_handler")
