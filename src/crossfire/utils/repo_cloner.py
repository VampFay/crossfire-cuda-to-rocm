"""
GitHub repo cloner — clones a repo and enumerates CUDA files for batch translation.

Used by the /translate-repo endpoint to handle multi-file CUDA codebases.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shutil
import signal
import tempfile
from pathlib import Path

from loguru import logger

_SAFE_GITHUB_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
MAX_REPO_FILES = 200
MAX_TOTAL_SOURCE_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_CLONED_DIR_BYTES = 50 * 1024 * 1024  # 50 MiB
CLONE_SIZE_POLL_INTERVAL = 0.25


def _validate_github_segment(value: str, label: str) -> str:
    """Validate GitHub owner or repo name strictly."""
    if not value or not _SAFE_GITHUB_SEGMENT_RE.match(value) or ".." in value or value == ".":
        raise ValueError(f"Invalid GitHub {label}: {value!r}")
    return value


def _validate_file_pattern(pattern: str) -> str:
    """Reject empty, absolute, or path-traversing glob patterns."""
    if not pattern or pattern.startswith(("/", "\\")):
        raise ValueError(f"Invalid file pattern: {pattern!r}")
    p = Path(pattern)
    if p.is_absolute() or ".." in p.parts or ".." in pattern:
        raise ValueError(f"Invalid file pattern (path traversal not allowed): {pattern!r}")
    return pattern


def parse_github_url(url: str) -> tuple[str, str]:
    """Parse a GitHub URL or 'owner/repo' shorthand.

    Returns (owner, repo) tuple.
    Raises ValueError if URL is invalid.
    """
    pattern = r"^(?:https?://)?(?:www\.)?github\.com/([^/]+)/([^/]+?)(?:\.git)?(?:/.*)?$"
    match = re.match(pattern, url.strip())
    if match:
        owner, repo = match.groups()
        return (
            _validate_github_segment(owner, "owner"),
            _validate_github_segment(repo, "repo"),
        )

    stripped = url.strip()
    if "/" in stripped and not stripped.startswith(("http://", "https://")):
        parts = stripped.split("/")
        if len(parts) == 2:
            return (
                _validate_github_segment(parts[0], "owner"),
                _validate_github_segment(parts[1], "repo"),
            )

    raise ValueError(f"Invalid GitHub URL: {url}")


def _get_directory_size_bytes(directory: Path) -> int:
    """Compute total regular-file byte size under ``directory`` without following symlinks."""
    total = 0
    for dirpath, _dirnames, filenames in os.walk(directory, followlinks=False):
        for fname in filenames:
            fp = Path(dirpath) / fname
            if fp.is_symlink():
                continue
            try:
                total += fp.lstat().st_size
            except OSError:
                continue
    return total


def _enforce_cloned_dir_limit(
    clone_path: Path, max_bytes: int = MAX_CLONED_DIR_BYTES
) -> int:
    """Verify total cloned directory size stays within ``max_bytes``; cleanup immediately on breach."""
    total_bytes = _get_directory_size_bytes(clone_path)
    if total_bytes > max_bytes:
        cleanup_repo(clone_path)
        raise ValueError(
            f"Cloned repository size ({total_bytes} bytes) exceeds "
            f"MAX_CLONED_DIR_BYTES ({max_bytes} bytes)."
        )
    return total_bytes


async def clone_repo(
    owner: str,
    repo: str,
    target_dir: Path | None = None,
    depth: int = 1,
    max_cloned_dir_bytes: int = MAX_CLONED_DIR_BYTES,
    size_poll_interval: float = CLONE_SIZE_POLL_INTERVAL,
) -> Path:
    """Clone a GitHub repo (shallow clone with blob size filter and live size guard)."""
    owner = _validate_github_segment(owner, "owner")
    repo = _validate_github_segment(repo, "repo")

    created_temp = target_dir is None
    if target_dir is None:
        target_dir = Path(tempfile.mkdtemp(prefix="crossfire_repo_"))
    else:
        target_dir = Path(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

    clone_url = f"https://github.com/{owner}/{repo}.git"
    clone_path = target_dir / repo

    logger.info(f"Cloning {owner}/{repo} to {clone_path}")

    cmd = [
        "git",
        "clone",
        "-c",
        "core.symlinks=false",
        "-c",
        "protocol.file.allow=never",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "submodule.recurse=false",
        "--depth",
        str(depth),
        "--filter=blob:limit=100k",
        "--",
        clone_url,
        str(clone_path),
    ]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )

        size_breached: list[int] = []

        async def _watch_clone_size() -> None:
            while True:
                if clone_path.exists():
                    current_bytes = await asyncio.to_thread(_get_directory_size_bytes, clone_path)
                    if current_bytes > max_cloned_dir_bytes:
                        size_breached.append(current_bytes)
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        return
                await asyncio.sleep(size_poll_interval)

        watcher_task = asyncio.create_task(_watch_clone_size())
        try:
            _stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=120)
        except TimeoutError as exc:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
            raise RuntimeError("Git clone timed out") from exc
        finally:
            watcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher_task

        if size_breached:
            cleanup_repo(clone_path)
            raise ValueError(
                f"Cloned repository size ({size_breached[0]} bytes) exceeds "
                f"MAX_CLONED_DIR_BYTES ({max_cloned_dir_bytes} bytes)."
            )

        if proc.returncode != 0:
            error_msg = stderr.decode(errors="replace")
            raise RuntimeError(f"Git clone failed: {error_msg}")

        _enforce_cloned_dir_limit(clone_path, max_bytes=max_cloned_dir_bytes)
        return clone_path
    except BaseException:
        if created_temp:
            cleanup_repo(target_dir)
        raise


def find_cuda_files(
    repo_path: Path,
    pattern: str = "**/*.cu",
    exclude_dirs: set | None = None,
    max_files: int = MAX_REPO_FILES,
    max_total_bytes: int = MAX_TOTAL_SOURCE_BYTES,
) -> list[Path]:
    """Find CUDA files in a repo, bounded by file count and total source bytes."""
    _validate_file_pattern(pattern)

    if exclude_dirs is None:
        exclude_dirs = {".git", "node_modules", "build", "dist", ".cache"}

    repo_path = Path(repo_path)
    repo_root = repo_path.resolve()
    files: list[Path] = []
    total_bytes = 0

    for f in repo_path.glob(pattern):
        if f.is_symlink():
            continue
        try:
            resolved = f.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(repo_root):
            continue
        try:
            rel_parts = f.relative_to(repo_path).parts
        except ValueError:
            rel_parts = f.parts
        if any(part in exclude_dirs for part in rel_parts):
            continue
        if not f.is_file():
            continue
        try:
            file_size = f.stat().st_size
        except OSError:
            continue
        if file_size > 100_000:
            continue
        if len(files) >= max_files:
            logger.warning(f"Repo enumeration reached MAX_REPO_FILES ({max_files}); stopping.")
            break
        if total_bytes + file_size > max_total_bytes:
            logger.warning(
                f"Repo enumeration reached MAX_TOTAL_SOURCE_BYTES ({max_total_bytes}); stopping."
            )
            break
        files.append(f)
        total_bytes += file_size

    return sorted(files)


def cleanup_repo(repo_path: Path) -> None:
    """Remove a cloned repo directory."""
    shutil.rmtree(repo_path, ignore_errors=True)


async def fetch_repo_contents(
    repo_url: str,
    file_pattern: str = "**/*.cu",
) -> dict:
    """Clone repo, find CUDA files, return metadata + sources."""
    _validate_file_pattern(file_pattern)
    owner, repo = parse_github_url(repo_url)
    clone_path = await clone_repo(owner, repo)
    try:
        _enforce_cloned_dir_limit(clone_path)
        cuda_files = find_cuda_files(clone_path, file_pattern)

        files_data = []
        total_bytes = 0
        for f in cuda_files:
            if len(files_data) >= MAX_REPO_FILES:
                break
            try:
                file_size = f.stat().st_size
                if total_bytes + file_size > MAX_TOTAL_SOURCE_BYTES:
                    logger.warning(
                        f"Repo source bytes cap ({MAX_TOTAL_SOURCE_BYTES}) reached; truncating."
                    )
                    break
                source = f.read_text(errors="replace")
                files_data.append({
                    "path": str(f.relative_to(clone_path)),
                    "filename": f.name,
                    "size_bytes": file_size,
                    "source": source,
                })
                total_bytes += file_size
            except OSError as e:
                logger.warning(f"Failed to read {f}: {e}")

        return {
            "owner": owner,
            "repo": repo,
            "clone_path": str(clone_path),
            "file_count": len(files_data),
            "files": files_data,
        }
    except BaseException:
        parent = clone_path.parent
        cleanup_repo(parent if parent.name.startswith("crossfire_repo_") else clone_path)
        raise
