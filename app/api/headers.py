"""No caching or type sniffing of API responses that can carry chart text (API audit F-17)."""

from __future__ import annotations

_PROTECTED_PREFIXES = ("/api/", "/cds-services")
_HEADERS = [(b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff")]


class NoStoreHeadersMiddleware:
    """Add Cache-Control: no-store and X-Content-Type-Options: nosniff to API responses."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope.get("path", "").startswith(_PROTECTED_PREFIXES):
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                present = {name.lower() for name, _ in message.get("headers", [])}
                extra = [(name, value) for name, value in _HEADERS if name not in present]
                message = {**message, "headers": list(message.get("headers", [])) + extra}
            await send(message)

        await self.app(scope, receive, send_with_headers)
