"""
RQ background task for translation jobs.

Uses asyncio.run() for clean event loop management — no resource leaks.
"""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from loguru import logger

from crossfire.agents.graph import run_agent
from crossfire.config import settings
from crossfire.jobs.store import get_job_store
from crossfire.schemas import TranslationResult


def _release_batch_snapshot(snapshot_dir: str | None, batch_id: str | None) -> None:
    """Decrement batch refcount in Redis and delete snapshot_dir when last job ends."""
    if not snapshot_dir:
        return
    snap_path = Path(snapshot_dir)
    if not snap_path.name.startswith("crossfire_inc_"):
        return

    should_delete = False
    if batch_id:
        try:
            import redis

            conn = redis.Redis.from_url(settings.redis_url, decode_responses=True)
            key = f"crossfire:snapshot:{batch_id}:remaining"
            remaining = int(conn.decr(key))
            if remaining <= 0:
                conn.delete(key)
                should_delete = True
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[RQ] Snapshot refcount check failed for batch {batch_id}: {e}")
    else:
        should_delete = True

    if should_delete:
        shutil.rmtree(snap_path, ignore_errors=True)


def translate_task(
    job_id: str,
    cuda_source: str,
    filename: str = "input.cu",
    force_remote: bool = False,
    max_iterations: int = 5,
    include_dirs: list[str] | None = None,
    allowed_include_roots: list[str] | None = None,
    snapshot_dir: str | None = None,
    batch_id: str | None = None,
) -> str:
    """Background translation task (runs in RQ worker).

    Uses asyncio.run() which creates and cleans up the event loop properly.
    No resource leaks across multiple jobs.

    Returns:
        job_id (for RQ result tracking).
    """
    logger.info(f"[RQ] Starting translation job {job_id} for {filename}")

    try:
        result: TranslationResult = asyncio.run(
            run_agent(
                job_id=job_id,
                cuda_source=cuda_source,
                filename=filename,
                force_remote=force_remote,
                max_iterations=max_iterations,
                include_dirs=include_dirs,
                allowed_include_roots=allowed_include_roots,
            )
        )

        # Persist to job store
        store = get_job_store()
        store.set(job_id, result)

        logger.info(
            f"[RQ] Job {job_id} complete: status={result.status}, "
            f"iterations={len(result.iterations)}"
        )
        return job_id

    except Exception as e:  # noqa: BLE001
        logger.exception(f"[RQ] Job {job_id} failed: {e}")

        # Store failure result (never leak raw internal exception details)
        result = TranslationResult(
            job_id=job_id,
            status="failed",
            cuda_source=cuda_source,
            error="Background translation task failed. Check worker logs for details.",
        )
        get_job_store().set(job_id, result)
        return job_id
    finally:
        _release_batch_snapshot(snapshot_dir, batch_id)
