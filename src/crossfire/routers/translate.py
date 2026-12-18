"""
Translation routes — POST /api/translate (always async, returns job_id immediately).

The endpoint NEVER blocks. It either:
1. Enqueues to RQ worker (production, with Redis)
2. Starts a background asyncio task (dev, without Redis)

Frontend polls GET /api/jobs/{job_id} or subscribes to:
- WebSocket: /ws/jobs/{job_id}
"""
from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException
from loguru import logger

from crossfire.config import settings
from crossfire.jobs.store import get_job_store
from crossfire.schemas import (
    JobStatus,
    TranslateRepoRequest,
    TranslateRequest,
    TranslationResult,
)

router = APIRouter()


@router.post("/translate")
async def translate(
    request: TranslateRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    """
    Translate a single CUDA file to ROCm.

    Always returns immediately with a job_id. Never blocks the HTTP request.
    The frontend should connect to WebSocket /ws/jobs/{job_id} for live updates,
    or poll GET /api/jobs/{job_id} for the result.
    """
    job_id = str(uuid.uuid4())

    logger.info(
        f"Translate request: job_id={job_id}, filename={request.filename}, "
        f"size={len(request.cuda_source)} chars"
    )

    max_iters = request.max_iterations or settings.agent_max_iterations

    store = get_job_store()
    initial_result = TranslationResult(
        job_id=job_id,
        status=JobStatus.QUEUED,
        cuda_source=request.cuda_source,
    )
    await store.aset(job_id, initial_result)

    # Try RQ first (production with Redis)
    rq_enqueued = False
    try:
        import redis
        from rq import Queue

        redis_conn = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        redis_conn.ping()

        queue = Queue("crossfire-queue", connection=redis_conn)
        from crossfire.jobs.translate_task import translate_task

        queue.enqueue(
            translate_task,
            job_id=job_id,
            cuda_source=request.cuda_source,
            filename=request.filename,
            force_remote=request.force_remote,
            max_iterations=max_iters,
            job_timeout=300,
            result_ttl=86400,
        )
        rq_enqueued = True
        logger.info(f"Enqueued RQ job {job_id}")
    except Exception as e:  # noqa: BLE001
        logger.warning(f"RQ unavailable ({e}), using background task")

    # Fallback: run as FastAPI background task (non-blocking)
    if not rq_enqueued:
        async def _run_translation():
            """Background translation task — does not block the HTTP response."""
            try:
                from crossfire.agents.graph import run_agent
                result = await run_agent(
                    job_id=job_id,
                    cuda_source=request.cuda_source,
                    filename=request.filename,
                    force_remote=request.force_remote,
                    max_iterations=max_iters,
                )
                await get_job_store().aset(job_id, result)
                logger.info(f"Background job {job_id} complete: {result.status}")
            except Exception as e:  # noqa: BLE001
                logger.exception(f"Background job {job_id} failed: {e}")
                result = TranslationResult(
                    job_id=job_id,
                    status=JobStatus.FAILED,
                    cuda_source=request.cuda_source,
                    error="Translation failed",
                    completed_at=datetime.now(UTC),
                )
                await get_job_store().aset(job_id, result)

        background_tasks.add_task(_run_translation)

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Translation queued. Connect to WebSocket or poll for updates.",
        "poll_url": f"/api/jobs/{job_id}",
        "ws_url": f"/ws/jobs/{job_id}",
    }


@router.post("/translate-sync")
async def translate_sync(request: TranslateRequest) -> TranslationResult:
    """
    Synchronous translation — blocks until complete.

    Use only for small files or testing. For production, use POST /translate
    which returns immediately with a job_id.
    """
    job_id = str(uuid.uuid4())
    from crossfire.agents.graph import run_agent

    try:
        result = await run_agent(
            job_id=job_id,
            cuda_source=request.cuda_source,
            filename=request.filename,
            force_remote=request.force_remote,
            max_iterations=request.max_iterations or settings.agent_max_iterations,
        )
        await get_job_store().aset(job_id, result)
        return result
    except Exception as e:
        logger.exception(f"Sync translation failed: {e}")
        raise HTTPException(status_code=500, detail="Translation failed") from e


_HEADER_SUFFIXES = frozenset({".cuh", ".h", ".hpp"})
_SNAPSHOT_SKIP_DIRS = frozenset({".git", "node_modules", "build", "dist", ".cache"})


def _create_header_snapshot(clone_path: Path) -> str | None:
    """Copy repo headers (.cuh/.h/.hpp) into an isolated per-batch snapshot directory.

    Preserves relative subdirectory layout, skips symlinks, and caps copied size at
    ``MAX_TOTAL_SOURCE_BYTES``. Returns ``None`` if no headers are present.
    """
    from crossfire.utils.repo_cloner import MAX_TOTAL_SOURCE_BYTES

    clone_root = clone_path.resolve()
    header_files: list[tuple[Path, Path]] = []
    total_bytes = 0

    for dirpath, dirnames, filenames in os.walk(clone_path, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _SNAPSHOT_SKIP_DIRS)
        for fname in sorted(filenames):
            src = Path(dirpath) / fname
            if src.is_symlink() or src.suffix.lower() not in _HEADER_SUFFIXES:
                continue
            try:
                resolved = src.resolve(strict=True)
            except OSError:
                continue
            if not resolved.is_relative_to(clone_root) or not resolved.is_file():
                continue
            try:
                size = resolved.stat().st_size
            except OSError:
                continue
            if total_bytes + size > MAX_TOTAL_SOURCE_BYTES:
                logger.warning(
                    f"Header snapshot reached MAX_TOTAL_SOURCE_BYTES ({MAX_TOTAL_SOURCE_BYTES}); stopping."
                )
                break
            header_files.append((resolved, resolved.relative_to(clone_root)))
            total_bytes += size
        else:
            continue
        break

    if not header_files:
        return None

    work_root = (settings.sandbox_workdir or "").strip() or None
    if work_root:
        os.makedirs(work_root, exist_ok=True)
    snap_dir = Path(tempfile.mkdtemp(prefix="crossfire_inc_", dir=work_root))
    for src, rel in header_files:
        dst = snap_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return str(snap_dir)


@router.post("/translate-repo")
async def translate_repo(request: TranslateRepoRequest) -> dict[str, Any]:
    """Translate an entire GitHub repository (batch)."""
    from crossfire.utils.repo_cloner import (
        cleanup_repo,
        fetch_repo_contents,
        parse_github_url,
    )

    try:
        owner, repo = parse_github_url(request.repo_url)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    batch_id = str(uuid.uuid4())
    logger.info(f"Repo translate request: batch={batch_id}, repo={owner}/{repo}")

    repo_data: dict[str, Any] | None = None
    snapshot_dir: str | None = None
    snapshot_prepared = False
    batch_counter_seeded = False
    batch_counter_key = f"crossfire:snapshot:{batch_id}:remaining"
    rq_redis_conn = None
    rq_enqueued_count = 0
    ordered_count = 0

    try:
        repo_data = await fetch_repo_contents(request.repo_url, request.file_pattern)

        if repo_data["file_count"] == 0:
            return {
                "batch_id": batch_id,
                "repo": f"{owner}/{repo}",
                "file_pattern": request.file_pattern,
                "status": "no_files",
                "message": f"No CUDA files found matching pattern '{request.file_pattern}'",
            }

        from crossfire.migration.build_migrator import generate_build_patches
        from crossfire.migration.planner import plan_migration, resolve_dependency_dag

        clone_path = Path(repo_data["clone_path"]) if repo_data.get("clone_path") else None
        plan = plan_migration(clone_path) if clone_path and clone_path.exists() else None
        dag = resolve_dependency_dag(clone_path) if clone_path and clone_path.exists() else []
        build_result = (
            generate_build_patches(clone_path) if clone_path and clone_path.exists() else None
        )

        # Map relative path -> DAG metadata (topological order + include_dirs)
        dag_index = {entry["path"]: entry for entry in dag}
        dag_rank = {entry["path"]: idx for idx, entry in enumerate(dag)}
        ordered_files = sorted(
            repo_data["files"],
            key=lambda f: dag_rank.get(f.get("path", ""), len(dag)),
        )
        ordered_count = len(ordered_files)

        store = get_job_store()
        job_ids = []

        for file_info in ordered_files:
            job_id = str(uuid.uuid4())
            job_ids.append(job_id)

            await store.aset(
                job_id,
                TranslationResult(
                    job_id=job_id,
                    status=JobStatus.QUEUED,
                    cuda_source=file_info["source"],
                    migration_plan=plan,
                ),
            )

            file_dag = dag_index.get(file_info.get("path", ""), {})
            include_dirs = file_dag.get("include_dirs", [])

            rq_ok = False
            try:
                import redis
                from rq import Queue

                if rq_redis_conn is None:
                    rq_redis_conn = redis.Redis.from_url(settings.redis_url, decode_responses=True)
                    rq_redis_conn.ping()
                queue = Queue("crossfire-queue", connection=rq_redis_conn)

                if not snapshot_prepared and clone_path and clone_path.exists():
                    snapshot_dir = _create_header_snapshot(clone_path)
                    snapshot_prepared = True
                if snapshot_dir and not batch_counter_seeded:
                    rq_redis_conn.set(batch_counter_key, ordered_count, ex=86400)
                    batch_counter_seeded = True

                from crossfire.jobs.translate_task import translate_task

                rq_include_dirs = [snapshot_dir] if snapshot_dir else None
                rq_allowed_roots = [snapshot_dir] if snapshot_dir else None
                queue.enqueue(
                    translate_task,
                    job_id=job_id,
                    cuda_source=file_info["source"],
                    filename=file_info["filename"],
                    include_dirs=rq_include_dirs,
                    allowed_include_roots=rq_allowed_roots,
                    snapshot_dir=snapshot_dir,
                    batch_id=batch_id if snapshot_dir else None,
                    job_timeout=300,
                    result_ttl=86400,
                )
                rq_ok = True
                rq_enqueued_count += 1
            except Exception as e:  # noqa: BLE001
                logger.debug(f"RQ enqueue failed ({e}), falling back to inline execution")

            if not rq_ok:
                # Inline for dev (will block, but repo translation is less frequent)
                from crossfire.agents.graph import run_agent
                allowed_roots = [str(clone_path)] if clone_path and clone_path.exists() else []
                result = await run_agent(
                    job_id=job_id,
                    cuda_source=file_info["source"],
                    filename=file_info["filename"],
                    include_dirs=include_dirs,
                    allowed_include_roots=allowed_roots,
                )
                result.migration_plan = plan
                await store.aset(job_id, result)

        return {
            "batch_id": batch_id,
            "repo": f"{owner}/{repo}",
            "file_pattern": request.file_pattern,
            "status": "queued" if (plan is None or plan.supported) else "blocked",
            "file_count": repo_data["file_count"],
            "job_ids": job_ids,
            "migration_plan": plan.model_dump(mode="json") if plan else None,
            "dependency_order": [f.get("path", f["filename"]) for f in ordered_files],
            "build_patches": build_result.combined_patch if build_result else "",
            "build_notes": build_result.notes if build_result else [],
            "message": f"Queued {len(job_ids)} CUDA files for translation.",
        }

    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Repo translation failed: {e}")
        raise HTTPException(500, "Repo translation failed") from e
    finally:
        if repo_data and repo_data.get("clone_path"):
            clone_path = Path(repo_data["clone_path"])
            parent = clone_path.parent
            if parent.name.startswith("crossfire_repo_"):
                cleanup_repo(parent)
            else:
                cleanup_repo(clone_path)

        if snapshot_dir:
            if rq_enqueued_count == 0:
                if batch_counter_seeded and rq_redis_conn is not None:
                    with contextlib.suppress(Exception):
                        rq_redis_conn.delete(batch_counter_key)
                shutil.rmtree(snapshot_dir, ignore_errors=True)
            elif batch_counter_seeded and rq_redis_conn is not None:
                unscheduled = ordered_count - rq_enqueued_count
                if unscheduled > 0:
                    try:
                        remaining = int(rq_redis_conn.decrby(batch_counter_key, unscheduled))
                        if remaining <= 0:
                            rq_redis_conn.delete(batch_counter_key)
                            shutil.rmtree(snapshot_dir, ignore_errors=True)
                    except Exception as e:  # noqa: BLE001
                        logger.warning(f"Failed to reconcile snapshot counter: {e}")


@router.get("/samples")
async def list_samples() -> dict[str, Any]:
    """List available CUDA sample programs."""
    samples_dir = Path(__file__).parent.parent.parent.parent / "samples" / "cuda"
    if not samples_dir.exists():
        return {"samples": []}

    samples = []
    for f in sorted(samples_dir.glob("*.cu")):
        size = f.stat().st_size
        samples.append({
            "filename": f.name,
            "size_bytes": size,
            "size_human": f"{size/1024:.1f} KB" if size > 1024 else f"{size} B",
            "path": f"/api/samples/{f.name}",
        })

    return {"samples": samples, "count": len(samples)}


@router.get("/samples/{filename}")
async def get_sample(filename: str) -> dict[str, str]:
    """Get a CUDA sample by filename."""
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(400, "Invalid filename")

    samples_dir = (Path(__file__).parent.parent.parent.parent / "samples" / "cuda").resolve()
    sample_path = samples_dir / filename

    if sample_path.is_symlink() or not sample_path.resolve().is_relative_to(samples_dir):
        raise HTTPException(400, "Invalid filename")

    if not sample_path.exists():
        raise HTTPException(404, f"Sample {filename} not found")

    return {"filename": filename, "source": sample_path.read_text()}
