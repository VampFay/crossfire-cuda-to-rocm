"""
Request body size limit middleware — rejects oversized HTTP payloads with 413.
"""
from __future__ import annotations

import os
from typing import Any

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class _RequestBodyTooLargeError(Exception):
    """Internal sentinel raised when streamed request body exceeds limit."""


class RequestSizeLimitMiddleware:
    """Pure ASGI middleware enforcing a maximum HTTP request body size."""

    def __init__(self, app: ASGIApp, max_body_bytes: int | None = None):
        self.app = app
        if max_body_bytes is None:
            max_body_bytes = int(os.environ.get("MAX_REQUEST_BODY_BYTES", str(1_048_576)))
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Fast path: reject declared Content-Length exceeding limit
        for name, value in scope.get("headers", ()):
            if name.lower() == b"content-length":
                try:
                    content_length = int(value.decode("ascii"))
                except (UnicodeDecodeError, ValueError):
                    resp = JSONResponse(
                        status_code=400,
                        content={"detail": "Invalid Content-Length header"},
                    )
                    await resp(scope, receive, send)
                    return
                if content_length > self.max_body_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={"detail": "Request body too large"},
                    )
                    await resp(scope, receive, send)
                    return

        total_bytes = 0
        too_large = False
        response_sent = False

        async def limited_receive() -> Message:
            nonlocal total_bytes, too_large
            message = await receive()
            if message["type"] == "http.request":
                total_bytes += len(message.get("body", b""))
                if total_bytes > self.max_body_bytes:
                    too_large = True
                    raise _RequestBodyTooLargeError()
            return message

        async def tracked_send(message: dict[str, Any]) -> None:
            nonlocal response_sent
            if too_large and not response_sent:
                return
            if message["type"] == "http.response.start":
                response_sent = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _RequestBodyTooLargeError:
            pass

        if too_large and not response_sent:
            resp = JSONResponse(
                status_code=413,
                content={"detail": "Request body too large"},
            )
            await resp(scope, receive, send)
