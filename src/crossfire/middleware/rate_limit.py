"""
Rate limiting middleware — protects demo from burning API credits.

Implements a simple in-memory rate limiter (token bucket per client IP).
For production, replace with Redis-backed limiter.

Default: 60 requests per minute per IP, burst of 100.
"""
from __future__ import annotations

import ipaddress
import os
import time
from collections import OrderedDict

from fastapi import Request, Response
from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware

from crossfire.middleware.basic_auth import sanitize_log_value


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Token bucket rate limiter per client IP with bounded LRU/TTL storage."""

    def __init__(
        self,
        app,
        requests_per_minute: int = 60,
        burst: int = 100,
        max_buckets: int = 10_000,
        bucket_ttl_seconds: float = 3600.0,
        trust_proxy_headers: bool | None = None,
    ):
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.burst = burst
        self.max_buckets = max_buckets
        self.bucket_ttl_seconds = bucket_ttl_seconds
        self.trust_proxy_headers = trust_proxy_headers
        # bucket[ip] = (tokens, last_refill_time)
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def _should_trust_proxy_headers(self) -> bool:
        if self.trust_proxy_headers is not None:
            return self.trust_proxy_headers
        return os.environ.get("TRUST_PROXY_HEADERS", "").strip().lower() == "true"

    def _get_client_ip(self, request: Request) -> str:
        if self._should_trust_proxy_headers():
            forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            if forwarded:
                try:
                    return str(ipaddress.ip_address(forwarded))
                except ValueError:
                    pass
        return request.client.host if request.client else "unknown"

    def _prune_buckets(self, now: float) -> None:
        """Evict expired buckets first, then oldest LRU entries if over max_buckets."""
        expired = [
            ip
            for ip, (_, last_refill) in self._buckets.items()
            if (now - last_refill) >= self.bucket_ttl_seconds
        ]
        for ip in expired:
            del self._buckets[ip]

        while len(self._buckets) >= self.max_buckets:
            self._buckets.popitem(last=False)

    async def dispatch(self, request: Request, call_next):
        # Skip rate limiting for health checks and static assets
        if request.url.path in ("/health", "/", "/docs", "/redoc", "/openapi.json"):
            return await call_next(request)

        client_ip = self._get_client_ip(request)
        now = time.time()

        if client_ip in self._buckets:
            tokens, last_refill = self._buckets[client_ip]
            if (now - last_refill) >= self.bucket_ttl_seconds:
                tokens = float(self.burst)
            else:
                elapsed = max(0.0, now - last_refill)
                tokens = min(
                    float(self.burst),
                    tokens + elapsed * (self.requests_per_minute / 60.0),
                )
        else:
            if len(self._buckets) >= self.max_buckets:
                self._prune_buckets(now)
            tokens = float(self.burst)

        if tokens < 1:
            self._buckets[client_ip] = (tokens, now)
            self._buckets.move_to_end(client_ip)
            logger.warning(f"Rate limit exceeded for IP {sanitize_log_value(client_ip)}")
            return Response(
                content='{"detail": "Rate limit exceeded."}',
                status_code=429,
                media_type="application/json",
                headers={"Retry-After": "60"},
            )

        # Consume one token
        self._buckets[client_ip] = (tokens - 1, now)
        self._buckets.move_to_end(client_ip)
        return await call_next(request)
