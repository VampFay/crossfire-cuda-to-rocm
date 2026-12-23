"""
Redis-backed job store — persists translation jobs across restarts.

Falls back to in-memory dict if Redis is unavailable (dev mode).
This replaces the old in-memory `_jobs` dict in routers/translate.py.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict

from loguru import logger

from crossfire.config import settings
from crossfire.schemas import TranslationResult


class JobStore:
    """Persistent job store with async Redis backend (SCAN) + in-memory fallback."""

    def __init__(self):
        self._redis = None  # redis.asyncio.Redis
        self._pool = None   # redis.asyncio.ConnectionPool
        self._sync_redis = None  # lazy sync client for RQ workers
        self._memory: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._memory_max_entries: int = 1000
        self._memory_ttl_seconds: float = 86400.0
        self._lock = threading.Lock()
        self._use_redis = False
        self._init_redis()

    def _init_redis(self):
        """Try to connect to Redis; fall back to in-memory if unavailable."""
        try:
            import redis
            import redis.asyncio as aioredis

            probe = redis.Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=1,
                socket_timeout=1,
            )
            try:
                probe.ping()
            finally:
                probe.close()

            self._pool = aioredis.ConnectionPool.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
                max_connections=20,
            )
            self._redis = aioredis.Redis(connection_pool=self._pool)
            self._use_redis = True
            logger.info(f"JobStore: Redis connected (async pool) at {settings.redis_url}")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"JobStore: Redis unavailable ({e}), using in-memory fallback")
            self._use_redis = False
            self._redis = None
            self._pool = None

    def _get_sync_redis(self):
        """Get a pooled sync Redis client for synchronous RQ worker callers."""
        if self._sync_redis is None:
            import redis

            self._sync_redis = redis.Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
        return self._sync_redis

    def _key(self, job_id: str) -> str:
        return f"crossfire:job:{job_id}"

    def _memory_prune_locked(self, now: float) -> None:
        cutoff = now - self._memory_ttl_seconds
        expired = [k for k, (ts, _) in self._memory.items() if ts < cutoff]
        for k in expired:
            del self._memory[k]
        while len(self._memory) > self._memory_max_entries:
            self._memory.popitem(last=False)

    def _memory_set(self, job_id: str, data: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._memory[job_id] = (now, data)
            self._memory.move_to_end(job_id)
            self._memory_prune_locked(now)

    def _memory_get(self, job_id: str) -> str | None:
        now = time.monotonic()
        with self._lock:
            entry = self._memory.get(job_id)
            if entry is None:
                return None
            ts, data = entry
            if (now - ts) > self._memory_ttl_seconds:
                del self._memory[job_id]
                return None
            return data

    def _memory_values(self) -> list[str]:
        now = time.monotonic()
        with self._lock:
            self._memory_prune_locked(now)
            return [data for _, data in self._memory.values()]

    async def aclose(self) -> None:
        """Close async/sync Redis clients and connection pools."""
        if self._redis is not None:
            aclose = getattr(self._redis, "aclose", None)
            if aclose:
                await aclose()
            else:
                close = getattr(self._redis, "close", None)
                if close:
                    close()
            self._redis = None
        if self._pool is not None:
            disconnect = getattr(self._pool, "disconnect", None)
            if disconnect:
                await disconnect()
            self._pool = None
        if self._sync_redis is not None:
            self._sync_redis.close()
            self._sync_redis = None

    # ---- Async API (used by FastAPI routes) ----

    async def aset(self, job_id: str, result: TranslationResult) -> None:
        """Save a translation result asynchronously."""
        data = result.model_dump_json()
        if self._use_redis and self._redis is not None:
            await self._redis.setex(self._key(job_id), 86400, data)
        else:
            self._memory_set(job_id, data)

    async def aget(self, job_id: str) -> TranslationResult | None:
        """Get a translation result by job_id asynchronously."""
        try:
            if self._use_redis and self._redis is not None:
                data = await self._redis.get(self._key(job_id))
            else:
                data = self._memory_get(job_id)

            if not data:
                return None

            return TranslationResult.model_validate_json(data)
        except Exception as e:  # noqa: BLE001
            logger.error(f"JobStore.aget failed for {job_id}: {e}")
            return None

    async def adelete(self, job_id: str) -> bool:
        """Delete a job asynchronously. Returns True if deleted."""
        if self._use_redis and self._redis is not None:
            deleted = await self._redis.delete(self._key(job_id))
            return deleted > 0
        with self._lock:
            if job_id in self._memory:
                del self._memory[job_id]
                return True
            return False

    async def alist(self, limit: int = 50) -> list[TranslationResult]:
        """List recent jobs (most recent first) using SCAN."""
        if self._use_redis and self._redis is not None:
            keys: list[str] = []
            async for key in self._redis.scan_iter(match="crossfire:job:*", count=100):
                keys.append(key)

            results: list[TranslationResult] = []
            for key in keys:
                data = await self._redis.get(key)
                if data:
                    try:
                        results.append(TranslationResult.model_validate_json(data))
                    except ValueError as e:
                        logger.debug(f"Skipping invalid cached job {key}: {e}")
            results.sort(key=lambda r: r.created_at, reverse=True)
            return results[:limit]

        items = self._memory_values()
        results = []
        for data in items:
            try:
                results.append(TranslationResult.model_validate_json(data))
            except ValueError as e:
                logger.debug(f"Skipping invalid in-memory job: {e}")
        results.sort(key=lambda r: r.created_at, reverse=True)
        return results[:limit]

    async def aclear(self) -> int:
        """Clear all jobs using SCAN. Returns count cleared."""
        if self._use_redis and self._redis is not None:
            deleted = 0
            batch: list[str] = []
            async for key in self._redis.scan_iter(match="crossfire:job:*", count=500):
                batch.append(key)
                if len(batch) >= 500:
                    deleted += await self._redis.delete(*batch)
                    batch.clear()
            if batch:
                deleted += await self._redis.delete(*batch)
            return deleted

        with self._lock:
            count = len(self._memory)
            self._memory.clear()
            return count

    async def acount(self) -> int:
        """Count total jobs using SCAN."""
        if self._use_redis and self._redis is not None:
            total = 0
            async for _ in self._redis.scan_iter(match="crossfire:job:*", count=500):
                total += 1
            return total

        with self._lock:
            return len(self._memory)

    # ---- Sync API (for RQ worker tasks like translate_task.py) ----

    def set(self, job_id: str, result: TranslationResult) -> None:
        """Save a translation result synchronously."""
        data = result.model_dump_json()
        if self._use_redis:
            self._get_sync_redis().setex(self._key(job_id), 86400, data)
        else:
            self._memory_set(job_id, data)

    def get(self, job_id: str) -> TranslationResult | None:
        """Get a translation result by job_id synchronously."""
        try:
            if self._use_redis:
                data = self._get_sync_redis().get(self._key(job_id))
            else:
                data = self._memory_get(job_id)

            if not data:
                return None

            return TranslationResult.model_validate_json(data)
        except Exception as e:  # noqa: BLE001
            logger.error(f"JobStore.get failed for {job_id}: {e}")
            return None

    def delete(self, job_id: str) -> bool:
        """Delete a job synchronously."""
        if self._use_redis:
            deleted = self._get_sync_redis().delete(self._key(job_id))
            return deleted > 0
        with self._lock:
            if job_id in self._memory:
                del self._memory[job_id]
                return True
            return False

    def list(self, limit: int = 50) -> list[TranslationResult]:
        """List recent jobs synchronously using SCAN."""
        if self._use_redis:
            sync_client = self._get_sync_redis()
            keys = list(sync_client.scan_iter(match="crossfire:job:*", count=100))
            results: list[TranslationResult] = []
            for key in keys:
                data = sync_client.get(key)
                if data:
                    try:
                        results.append(TranslationResult.model_validate_json(data))
                    except ValueError as e:
                        logger.debug(f"Skipping invalid cached job {key}: {e}")
            results.sort(key=lambda r: r.created_at, reverse=True)
            return results[:limit]

        items = self._memory_values()
        results = []
        for data in items:
            try:
                results.append(TranslationResult.model_validate_json(data))
            except ValueError as e:
                logger.debug(f"Skipping invalid in-memory job: {e}")
        results.sort(key=lambda r: r.created_at, reverse=True)
        return results[:limit]

    def clear(self) -> int:
        """Clear all jobs synchronously using SCAN."""
        if self._use_redis:
            sync_client = self._get_sync_redis()
            deleted = 0
            batch: list[str] = []
            for key in sync_client.scan_iter(match="crossfire:job:*", count=500):
                batch.append(key)
                if len(batch) >= 500:
                    deleted += sync_client.delete(*batch)
                    batch.clear()
            if batch:
                deleted += sync_client.delete(*batch)
            return deleted

        with self._lock:
            count = len(self._memory)
            self._memory.clear()
            return count

    def count(self) -> int:
        """Count total jobs synchronously using SCAN."""
        if self._use_redis:
            sync_client = self._get_sync_redis()
            return sum(1 for _ in sync_client.scan_iter(match="crossfire:job:*", count=500))

        with self._lock:
            return len(self._memory)


# Singleton
_job_store: JobStore | None = None


def get_job_store() -> JobStore:
    """Get the singleton JobStore instance."""
    global _job_store
    if _job_store is None:
        _job_store = JobStore()
    return _job_store
