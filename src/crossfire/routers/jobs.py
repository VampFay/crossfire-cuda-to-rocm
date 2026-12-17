"""
Job management routes — uses Redis-backed JobStore.

IMPORTANT: Static routes (/jobs/stats, /jobs/clear) MUST be defined BEFORE
dynamic routes (/jobs/{job_id}) so FastAPI matches them first.
"""
from __future__ import annotations

import statistics

from fastapi import APIRouter, HTTPException
from loguru import logger

from crossfire.jobs.store import get_job_store
from crossfire.schemas import JobStatsResponse, JobStatusResponse, TranslationResult

router = APIRouter()


# ============================================================
# Static routes — MUST come before /jobs/{job_id}
# ============================================================

@router.get("/jobs/stats", response_model=JobStatsResponse)
async def job_stats() -> JobStatsResponse:
    """Get job store statistics."""
    store = get_job_store()
    jobs = await store.alist(limit=1000)

    status_counts: dict[str, int] = {}
    verification_counts: dict[str, int] = {}
    max_errors: list[float] = []
    latencies_ms: list[float] = []

    for j in jobs:
        status_key = j.status.value if hasattr(j.status, "value") else str(j.status)
        status_counts[status_key] = status_counts.get(status_key, 0) + 1
        vl = j.verification_level.value if hasattr(j.verification_level, "value") else str(j.verification_level)
        verification_counts[vl] = verification_counts.get(vl, 0) + 1
        if j.diff is not None and j.diff.success and j.diff.max_abs_error is not None:
            max_errors.append(float(j.diff.max_abs_error))
        if j.total_latency_ms > 0:
            latencies_ms.append(float(j.total_latency_ms))

    median_max_error = float(statistics.median(max_errors)) if max_errors else None
    median_latency_ms = float(statistics.median(latencies_ms)) if latencies_ms else None

    return JobStatsResponse(
        total_jobs=await store.acount(),
        by_status=status_counts,
        by_verification_level=verification_counts,
        storage="redis" if store._use_redis else "memory",
        median_max_error=median_max_error,
        median_latency_ms=median_latency_ms,
    )


@router.post("/jobs/clear")
async def clear_jobs() -> dict:
    """Clear all jobs (admin/debug)."""
    store = get_job_store()
    count = await store.aclear()
    logger.info(f"Cleared {count} jobs")
    return {"cleared": count}


@router.get("/jobs", response_model=list[JobStatusResponse])
async def list_jobs(limit: int = 50) -> list[JobStatusResponse]:
    """List recent jobs with real progress and verification level."""
    store = get_job_store()
    jobs = await store.alist(limit=limit)
    return [
        JobStatusResponse(
            job_id=j.job_id,
            status=j.status,
            verification_level=j.verification_level,
            progress=_compute_progress(j),
            current_state=j.status,
            iteration=len(j.iterations),
            message=j.error,
            stub_mode=j.stub_mode,
        )
        for j in jobs
    ]


def _compute_progress(job: TranslationResult) -> float:
    """Derive a 0-1 progress value from job state + iteration count."""
    if job.status == "done":
        return 1.0
    if job.status == "failed":
        return 1.0  # terminal state
    if job.cache_hit:
        return 1.0
    state_progress = {
        "queued": 0.0, "analyzing": 0.1, "translating": 0.25,
        "compiling": 0.5, "running": 0.75, "diffing": 0.9, "debugging": 0.4,
    }
    base = state_progress.get(job.status, 0.0)
    if job.budget and job.iterations:
        iter_frac = len(job.iterations) / max(job.budget.max_attempts, 1)
        base = min(base + 0.1 * iter_frac, 0.95)
    return base


# ============================================================
# Dynamic routes — MUST come after static routes
# ============================================================

@router.get("/jobs/{job_id}", response_model=TranslationResult)
async def get_job(job_id: str) -> TranslationResult:
    """Get full result of a translation job."""
    store = get_job_store()
    result = await store.aget(job_id)
    if result is None:
        raise HTTPException(404, f"Job {job_id} not found")
    return result


@router.delete("/jobs/{job_id}")
async def delete_job(job_id: str) -> dict:
    """Delete a job from the store."""
    store = get_job_store()
    if await store.adelete(job_id):
        logger.info(f"Deleted job {job_id}")
        return {"status": "deleted", "job_id": job_id}
    raise HTTPException(404, f"Job {job_id} not found")
