"""Stop a request's model work when the caller goes away (agentic audit M5, story S-budget-2).

Before this, a clinician who closed the page left the orchestration running: every remaining model
call still went to the single 7B and delayed the requests queued behind it.

This is a pure ASGI middleware because `Request.is_disconnected()` never reports a disconnect behind
Starlette's BaseHTTPMiddleware, which the auth middleware uses: the cancelled poll drops the message.
"""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

# Routes that run model work. Writes (feedback, storage) are left to finish.
_WATCHED = ("/api/v1/pipelines/", "/api/v1/differential", "/cds-services/")


def _watched(scope) -> bool:
    path = scope.get("path", "")
    return (
        scope.get("type") == "http"
        and scope.get("method") == "POST"
        and path.startswith(_WATCHED)
        and not path.rstrip("/").endswith("/feedback")
    )


def _keeps_running(scope) -> bool:
    """A numbered stream survives a reload. Stop cancels it through the cancel route."""
    path = str(scope.get("path") or "")
    if not path.rstrip("/").endswith("/chat/stream"):
        return False
    headers = {key.decode().lower(): value.decode() for key, value in scope.get("headers") or []}
    return bool(headers.get("x-medswin-run"))


class CancelOnDisconnectMiddleware:
    """Cancel the downstream app when the client disconnects before the response is complete."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if not _watched(scope):
            await self.app(scope, receive, send)
            return
        inbox: asyncio.Queue = asyncio.Queue()
        finished = False

        async def app_send(message):
            nonlocal finished
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finished = True
            await send(message)

        async def watch():
            # The only reader of the server's receive: the app reads the same messages from inbox.
            while True:
                message = await receive()
                await inbox.put(message)
                if message["type"] == "http.disconnect":
                    return

        app_task = asyncio.ensure_future(self.app(scope, inbox.get, app_send))
        watcher = asyncio.ensure_future(watch())
        try:
            done, _ = await asyncio.wait({app_task, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if app_task not in done and not finished:
                if _keeps_running(scope):
                    logger.warning("Caller disconnected from %s; numbered run kept for resume", scope.get("path"))
                    return
                app_task.cancel()
                logger.warning("Caller disconnected from %s; cancelled its model work", scope.get("path"))
                try:
                    await app_task
                except asyncio.CancelledError:
                    pass
                return
            await app_task
        finally:
            watcher.cancel()
            if not app_task.done() and not _keeps_running(scope):
                app_task.cancel()
