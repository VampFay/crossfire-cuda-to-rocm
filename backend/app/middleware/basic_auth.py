"""
Basic auth middleware — protects demo from unauthorized access.

When DEMO_BASIC_AUTH_USER and DEMO_BASIC_AUTH_PASS are set in env,
all requests must include basic auth credentials.

Disable by leaving both env vars empty (default — open demo).
"""
from __future__ import annotations

import base64
import binascii
import os
import re
import secrets

from fastapi import Request, Response
from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware

_CONTROL_CHARS_RE = re.compile(r"[\r\n\x00-\x1f\x7f]+")


def sanitize_log_value(value: str, max_len: int = 128) -> str:
    """Strip CR/LF and other control characters before logging user-controlled values."""
    return _CONTROL_CHARS_RE.sub("_", value)[:max_len]


def is_basic_auth_enabled() -> bool:
    """Return True when both DEMO_BASIC_AUTH_USER and DEMO_BASIC_AUTH_PASS are set."""
    return bool(
        os.environ.get("DEMO_BASIC_AUTH_USER", "")
        and os.environ.get("DEMO_BASIC_AUTH_PASS", "")
    )


def verify_basic_auth_header(auth_header: str | None) -> bool:
    """Verify an HTTP Authorization Basic header against configured env credentials.

    Returns True when auth is disabled or credentials match.
    """
    expected_user = os.environ.get("DEMO_BASIC_AUTH_USER", "")
    expected_pass = os.environ.get("DEMO_BASIC_AUTH_PASS", "")
    if not (expected_user and expected_pass):
        return True

    if not auth_header or not auth_header.startswith("Basic "):
        return False

    try:
        encoded = auth_header[6:]
        decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
        username, password = decoded.split(":", 1)
    except (ValueError, UnicodeDecodeError, binascii.Error) as e:
        logger.warning(f"Auth header parse error: {sanitize_log_value(str(e))}")
        return False

    user_ok = secrets.compare_digest(username, expected_user)
    pass_ok = secrets.compare_digest(password, expected_pass)

    if not (user_ok and pass_ok):
        logger.warning(f"Auth failed for username: {sanitize_log_value(username)}")
        return False

    return True


class BasicAuthMiddleware(BaseHTTPMiddleware):
    """HTTP Basic Auth middleware.

    Only enforces auth when DEMO_BASIC_AUTH_USER and DEMO_BASIC_AUTH_PASS
    are both set in the environment. Otherwise, all requests pass through.
    """

    # Paths that don't require auth (health checks, etc.)
    PUBLIC_PATHS = frozenset({"/health"})

    def __init__(self, app):
        super().__init__(app)
        self.username = os.environ.get("DEMO_BASIC_AUTH_USER", "")
        self.password = os.environ.get("DEMO_BASIC_AUTH_PASS", "")
        self.enabled = bool(self.username and self.password)
        if self.enabled:
            logger.info(f"Basic auth enabled (user: {sanitize_log_value(self.username)})")
        else:
            logger.info("Basic auth disabled (open demo)")

    async def dispatch(self, request: Request, call_next):
        if not is_basic_auth_enabled():
            return await call_next(request)

        if request.url.path in self.PUBLIC_PATHS:
            return await call_next(request)

        if not verify_basic_auth_header(request.headers.get("Authorization")):
            return self._unauthorized_response()

        return await call_next(request)

    def _unauthorized_response(self) -> Response:
        return Response(
            content='{"detail": "Unauthorized. Provide valid Basic auth credentials."}',
            status_code=401,
            media_type="application/json",
            headers={"WWW-Authenticate": 'Basic realm="Crossfire Demo"'},
        )
