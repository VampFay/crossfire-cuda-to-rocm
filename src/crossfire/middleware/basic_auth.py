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


def _env_flag(name: str) -> bool:
    """Parse an environment boolean flag (true/1/yes -> True)."""
    return os.environ.get(name, "").strip().lower() in ("true", "1", "yes")


def _unauthenticated_allowed() -> bool:
    """Unauthenticated API access requires explicit opt-in or stub sandbox mode."""
    return _env_flag("ALLOW_UNAUTHENTICATED_API") or _env_flag("ALLOW_STUB_SANDBOX")


def sanitize_log_value(value: str, max_len: int = 128) -> str:
    """Strip CR/LF and other control characters before logging user-controlled values."""
    return _CONTROL_CHARS_RE.sub("_", value)[:max_len]


def is_basic_auth_enabled() -> bool:
    """Return True whenever requests must be authenticated (including fail-closed states)."""
    user = os.environ.get("DEMO_BASIC_AUTH_USER", "")
    pw = os.environ.get("DEMO_BASIC_AUTH_PASS", "")
    if bool(user) != bool(pw):
        return True
    if user and pw:
        return True
    return not _unauthenticated_allowed()


def verify_basic_auth_header(auth_header: str | None) -> bool:
    """Verify an HTTP Authorization Basic header against configured env credentials.

    Fails closed when only one of DEMO_BASIC_AUTH_USER/PASS is set, or when
    neither credential is set and ALLOW_UNAUTHENTICATED_API / ALLOW_STUB_SANDBOX
    are not explicitly enabled.
    """
    expected_user = os.environ.get("DEMO_BASIC_AUTH_USER", "")
    expected_pass = os.environ.get("DEMO_BASIC_AUTH_PASS", "")

    if bool(expected_user) != bool(expected_pass):
        logger.error(
            "Partial Basic Auth config (only one of DEMO_BASIC_AUTH_USER / "
            "DEMO_BASIC_AUTH_PASS set); failing closed."
        )
        return False

    if not expected_user and not expected_pass:
        if _unauthenticated_allowed():
            return True
        logger.warning(
            "Unauthenticated request denied: configure DEMO_BASIC_AUTH_USER/"
            "DEMO_BASIC_AUTH_PASS or set ALLOW_UNAUTHENTICATED_API=true."
        )
        return False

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

    Fails closed if only one of DEMO_BASIC_AUTH_USER / DEMO_BASIC_AUTH_PASS is set,
    or if no credentials are set unless ALLOW_UNAUTHENTICATED_API=true (or
    ALLOW_STUB_SANDBOX=true in local test/dev runs).
    """

    # Paths that don't require auth (health checks, etc.)
    PUBLIC_PATHS = frozenset({"/health"})

    def __init__(self, app):
        super().__init__(app)
        self.username = os.environ.get("DEMO_BASIC_AUTH_USER", "")
        self.password = os.environ.get("DEMO_BASIC_AUTH_PASS", "")
        if bool(self.username) != bool(self.password):
            raise RuntimeError(
                "Partial Basic Auth configuration: both DEMO_BASIC_AUTH_USER and "
                "DEMO_BASIC_AUTH_PASS must be set."
            )
        self.enabled = bool(self.username and self.password)
        if self.enabled:
            logger.info(f"Basic auth enabled (user: {sanitize_log_value(self.username)})")
        elif _unauthenticated_allowed():
            logger.warning(
                "Basic auth disabled (ALLOW_UNAUTHENTICATED_API or ALLOW_STUB_SANDBOX is true)"
            )
        else:
            logger.warning(
                "API authentication failing closed: set DEMO_BASIC_AUTH_USER/"
                "DEMO_BASIC_AUTH_PASS or ALLOW_UNAUTHENTICATED_API=true"
            )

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
