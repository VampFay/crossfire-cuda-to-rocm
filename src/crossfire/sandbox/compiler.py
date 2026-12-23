"""
ROCm sandbox client — compiles and runs translated HIP code on AMD GPU.

Two execution modes:
  1. Ephemeral Docker mode (compile/run): launches an isolated, unprivileged
     ephemeral `docker run --rm` container per job with `--network=none`,
     `--read-only`, `--cap-drop=ALL`, `--pids-limit=64`, `--user 65534:65534`,
     and ONLY the single job's temporary directory mounted at `/work`.
  2. Direct mode (compile_direct/run_direct): executes `hipcc` and binaries
     directly on the host. Strictly disabled by default and gated behind
     `ALLOW_UNSAFE_LOCAL_EXEC=true`.

Security:
  - Filenames are whitelisted to ^[A-Za-z0-9_.-]+$ before any path construction.
  - No `bash -c` or shell interpolation — all subprocesses use explicit arg lists.
  - Subprocesses run in a new session (`start_new_session=True`) and are killed
    via `os.killpg(..., signal.SIGKILL)` on timeout.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from loguru import logger

from crossfire.config import settings
from crossfire.schemas import CompilerDiagnostic, CompileResult, DiffResult, RunResult

# Filename whitelist — same regex as TranslateRequest validator.
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_\-\.]+$")

DEFAULT_SANDBOX_IMAGE = "rocm/pytorch:rocm7.2.3_ubuntu24.04_py3.11_pytorch_3.0"

# Diagnostic pattern emitted by hipcc / clang++ on stderr
_DIAGNOSTIC_RE = re.compile(
    r"^(?P<file>[^:\n]+):(?P<line>\d+):(?P<column>\d+):\s*"
    r"(?P<severity>error|warning|note):\s*(?P<message>.+)$"
)

# Map detected HIP/ROCm headers or API symbols to linker flags
_LIBRARY_LINK_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r'#\s*include\s*[<"](?:hipblas|hipblaslt|rocblas)[^>"]*[>"]'
            r"|\b(?:hip|roc)blas[A-Za-z0-9_]*\b",
            re.IGNORECASE,
        ),
        "-lhipblas",
    ),
    (
        re.compile(
            r'#\s*include\s*[<"]miopen[^>"]*[>"]|\bmiopen[A-Za-z0-9_]*\b',
            re.IGNORECASE,
        ),
        "-lMIOpen",
    ),
    (
        re.compile(
            r'#\s*include\s*[<"](?:hipfft|rocfft)[^>"]*[>"]'
            r"|\b(?:hip|roc)fft[A-Za-z0-9_]*\b",
            re.IGNORECASE,
        ),
        "-lhipfft",
    ),
    (
        re.compile(
            r'#\s*include\s*[<"](?:hiprand|rocrand)[^>"]*[>"]'
            r"|\b(?:hip|roc)rand[A-Za-z0-9_]*\b",
            re.IGNORECASE,
        ),
        "-lhiprand",
    ),
    (
        re.compile(
            r'#\s*include\s*[<"](?:hipsparse|rocsparse)[^>"]*[>"]'
            r"|\b(?:hip|roc)sparse[A-Za-z0-9_]*\b",
            re.IGNORECASE,
        ),
        "-lrocsparse",
    ),
    (
        re.compile(
            r'#\s*include\s*[<"](?:hipsolver|rocsolver)[^>"]*[>"]'
            r"|\b(?:hip|roc)solver[A-Za-z0-9_]*\b",
            re.IGNORECASE,
        ),
        "-lrocsolver",
    ),
)

# Keys whose baseline value represents an upper bound (actual <= max(baseline, threshold))
_UPPER_BOUND_KEYS = frozenset({"max_error", "max_abs_error", "error", "mse", "rmse"})

# Non-deterministic timing keys excluded from strict 1e-5 equality
_TIMING_KEYS = frozenset({"kernel_time_ms", "runtime_ms", "elapsed_ms", "execution_time_ms"})


def _sanitize_filename(filename: str) -> str:
    """Validate filename is safe for path construction and command args.

    Raises ValueError if the filename contains path separators, traversal
    sequences, shell metacharacters, or any character outside [A-Za-z0-9_.-].
    """
    if not filename or not _SAFE_FILENAME_RE.match(filename):
        raise ValueError(f"Unsafe filename rejected: {filename!r}")
    if ".." in filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Path traversal attempt rejected: {filename!r}")
    return filename


def _detect_linker_flags(hip_source: str) -> list[str]:
    """Derive hipcc linker flags dynamically from detected includes/symbols."""
    flags: list[str] = []
    for pattern, flag in _LIBRARY_LINK_RULES:
        if pattern.search(hip_source) and flag not in flags:
            flags.append(flag)
    return flags


def _parse_diagnostics(stderr_text: str) -> list[CompilerDiagnostic]:
    """Parse structured CompilerDiagnostic objects from hipcc stderr output."""
    if not stderr_text:
        return []
    lines = stderr_text.splitlines()
    diagnostics: list[CompilerDiagnostic] = []
    for idx, line in enumerate(lines):
        match = _DIAGNOSTIC_RE.match(line.strip())
        if not match:
            continue
        snippet: str | None = None
        if idx + 1 < len(lines):
            candidate = lines[idx + 1]
            if (
                candidate.strip()
                and not _DIAGNOSTIC_RE.match(candidate.strip())
                and not re.match(r"^\d+\s+(?:warning|error)s?\s+generated\.", candidate.strip())
            ):
                snippet = candidate.rstrip()
        diagnostics.append(
            CompilerDiagnostic(
                file=match.group("file"),
                line=int(match.group("line")),
                column=int(match.group("column")),
                severity=match.group("severity"),  # type: ignore[arg-type]
                message=match.group("message").strip(),
                code_snippet=snippet,
            )
        )
    return diagnostics


def _extract_warnings(stderr_text: str) -> str | None:
    """Extract warning text from hipcc stderr."""
    if not stderr_text or not stderr_text.strip():
        return None
    return stderr_text.strip()


def _is_numeric_scalar(value: Any) -> bool:
    """True for int/float scalars, explicitly excluding bool (which subclasses int)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _contains_bool(value: Any) -> bool:
    """Recursively check whether a sequence contains any bool element."""
    if isinstance(value, bool):
        return True
    if isinstance(value, (list, tuple)):
        return any(_contains_bool(item) for item in value)
    return False


class SandboxClient:
    """Client for the ROCm sandbox container."""

    # Marker pattern for structured output (all CUDA samples use this)
    OUTPUT_BEGIN_MARKER = "===OUTPUT_BEGIN==="
    OUTPUT_END_MARKER = "===OUTPUT_END==="

    def __init__(
        self,
        container: str | None = None,
        image: str | None = None,
        sandbox_workdir: str | None = None,
        allowed_include_roots: Sequence[str | Path] | None = None,
    ):
        self.container = container or settings.sandbox_container
        self.image = image or os.environ.get("SANDBOX_IMAGE", DEFAULT_SANDBOX_IMAGE)
        self.sandbox_workdir = (
            sandbox_workdir.strip()
            if sandbox_workdir is not None
            else (settings.sandbox_workdir or "").strip()
        )
        self.allowed_include_roots: list[Path] = [
            Path(root).resolve() for root in (allowed_include_roots or ())
        ]
        self._attestation_cache: dict[str, Any] | None = None

    # ============================================================
    # Availability & policy checks
    # ============================================================

    _AVAILABILITY_TTL_SECONDS = 15.0
    _availability_cache: ClassVar[dict[str, tuple[float, bool]]] = {}
    _availability_lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def reset_availability_cache(cls) -> None:
        """Clear cached Docker availability probe results."""
        with cls._availability_lock:
            cls._availability_cache.clear()

    def is_available(self) -> bool:
        """Check if Docker and the configured sandbox container are available (TTL-cached)."""
        now = time.monotonic()
        with self._availability_lock:
            cached = self._availability_cache.get(self.container)
            if cached is not None and (now - cached[0]) < self._AVAILABILITY_TTL_SECONDS:
                return cached[1]

        available = False
        try:
            docker_check = subprocess.run(
                ["docker", "--version"],
                check=False, capture_output=True, text=True, timeout=2,
            )
            if docker_check.returncode == 0:
                result = subprocess.run(
                    ["docker", "ps", "--filter", f"name={self.container}", "-q"],
                    check=False, capture_output=True, text=True, timeout=2,
                )
                available = bool(result.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            available = False

        with self._availability_lock:
            self._availability_cache[self.container] = (now, available)
        return available

    def is_direct_mode(self) -> bool:
        """True when hipcc is available on PATH and local execution is explicitly allowed."""
        return self._allow_unsafe_local_exec() and shutil.which("hipcc") is not None

    def _allow_stub(self) -> bool:
        """Stub mode is OFF by default. Must be explicitly enabled for dev."""
        return os.environ.get("ALLOW_STUB_SANDBOX", "false").lower() in ("true", "1", "yes")

    def _allow_unsafe_local_exec(self) -> bool:
        """Direct host execution is disabled by default; requires ALLOW_UNSAFE_LOCAL_EXEC=true."""
        return os.environ.get("ALLOW_UNSAFE_LOCAL_EXEC", "false").strip().lower() == "true"

    # ============================================================
    # GPU attestation — captures hardware evidence for every result
    # ============================================================

    def collect_attestation(self) -> dict[str, Any]:
        """Collect GPU attestation evidence synchronously (cached per instance).

        Called at compile time so every result carries proof of which hardware
        and toolchain it ran on. Never fabricates — returns stub_mode=True if
        anything is unavailable.
        """
        if self._attestation_cache is not None:
            return dict(self._attestation_cache)

        attestation: dict[str, Any] = {
            "gpu_model": "",
            "architecture": "",
            "rocm_version": "",
            "hipcc_version": "",
            "driver_version": "",
            "compiler_flags": ["-O2", f"--offload-arch={settings.pytorch_rocm_arch}"],
            "stub_mode": False,
        }

        try:
            r = subprocess.run(
                ["hipcc", "--version"],
                check=False, capture_output=True, text=True, timeout=3,
            )
            if r.returncode == 0:
                attestation["hipcc_version"] = r.stdout.strip().split("\n")[0] if r.stdout else ""
        except (OSError, subprocess.SubprocessError) as e:
            logger.debug(f"hipcc version check failed: {e}")

        try:
            for path in ["/opt/rocm/.info/version", "/opt/rocm/version"]:
                if os.path.exists(path):
                    with open(path) as f:
                        attestation["rocm_version"] = f.read().strip()
                    break
        except OSError as e:
            logger.debug(f"ROCm version file read failed: {e}")

        try:
            r = subprocess.run(
                ["rocm-smi", "--showproductname"],
                check=False, capture_output=True, text=True, timeout=3,
            )
            if r.returncode == 0 and r.stdout:
                out = r.stdout
                attestation["driver_version"] = out[:300]
                if "MI300" in out or "mi300" in out.lower():
                    attestation["gpu_model"] = "AMD Instinct MI300X"
                    attestation["architecture"] = "gfx942"
                elif "MI250" in out or "mi250" in out.lower():
                    attestation["gpu_model"] = "AMD Instinct MI250X"
                    attestation["architecture"] = "gfx90a"
                elif "MI100" in out or "mi100" in out.lower():
                    attestation["gpu_model"] = "AMD Instinct MI100"
                    attestation["architecture"] = "gfx908"
        except (OSError, subprocess.SubprocessError) as e:
            logger.debug(f"rocm-smi check failed: {e}")

        if not attestation["gpu_model"]:
            try:
                r = subprocess.run(
                    ["rocminfo"], check=False, capture_output=True, text=True, timeout=5,
                )
                if r.returncode == 0 and r.stdout:
                    out = r.stdout
                    if "gfx942" in out:
                        attestation["gpu_model"] = "AMD Instinct MI300X"
                        attestation["architecture"] = "gfx942"
                    elif "gfx90a" in out:
                        attestation["gpu_model"] = "AMD Instinct MI250X"
                        attestation["architecture"] = "gfx90a"
                    elif "gfx908" in out:
                        attestation["gpu_model"] = "AMD Instinct MI100"
                        attestation["architecture"] = "gfx908"
                    elif "MI300" in out:
                        attestation["gpu_model"] = "AMD Instinct MI300X"
                        attestation["architecture"] = "gfx942"
            except (OSError, subprocess.SubprocessError) as e:
                logger.debug(f"rocminfo check failed: {e}")

        if not attestation["gpu_model"] and os.path.exists("/dev/kfd"):
            attestation["gpu_model"] = "AMD GPU (device detected via /dev/kfd)"
            attestation["architecture"] = settings.pytorch_rocm_arch

        if not attestation["gpu_model"]:
            attestation["stub_mode"] = True
            attestation["gpu_model"] = "Demo Mode (no GPU detected)"

        self._attestation_cache = dict(attestation)
        return attestation

    async def collect_attestation_async(self) -> dict[str, Any]:
        """Async wrapper around collect_attestation() that never blocks the event loop."""
        if self._attestation_cache is not None:
            return dict(self._attestation_cache)
        return await asyncio.to_thread(self.collect_attestation)

    # ============================================================
    # Ephemeral container command builder & process helper
    # ============================================================

    def _resolve_host_job_dir(self, job_dir: str) -> str:
        """Map container job_dir to host path when SANDBOX_HOST_WORKDIR is set."""
        host_root = (settings.sandbox_host_workdir or "").strip()
        if not host_root:
            return job_dir
        return os.path.join(host_root, os.path.basename(job_dir))

    def _create_job_dir(self) -> str:
        """Create an isolated temporary job directory."""
        work_root = self.sandbox_workdir or (settings.sandbox_workdir or "").strip() or None
        if work_root:
            os.makedirs(work_root, exist_ok=True)
        return tempfile.mkdtemp(prefix="crossfire_job_", dir=work_root)

    def _validate_include_dirs(
        self,
        include_dirs: Sequence[str | Path] | None,
        allowed_include_roots: Sequence[str | Path] | None = None,
    ) -> list[Path]:
        """Validate include_dirs are real directories inside sandbox_workdir or allowed_include_roots."""
        if not include_dirs:
            return []

        explicit_roots: list[Path] = list(self.allowed_include_roots)
        work_root = self.sandbox_workdir or (settings.sandbox_workdir or "").strip()
        if work_root:
            explicit_roots.append(Path(work_root).resolve())
        for root in (allowed_include_roots or ()):
            explicit_roots.append(Path(root).resolve())

        validated: list[Path] = []
        for raw in include_dirs:
            raw_str = str(raw).strip()
            if not raw_str:
                raise ValueError(f"Invalid empty include_dir entry: {raw!r}")
            try:
                resolved = Path(raw_str).resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise ValueError(f"Include directory does not exist: {raw!r}") from exc
            if not resolved.is_dir():
                raise ValueError(f"Include path is not a directory: {raw!r}")

            if not any(resolved.is_relative_to(root) for root in explicit_roots):
                raise ValueError(
                    f"Include directory {raw!r} is outside permitted sandbox_workdir / allowed_include_roots."
                )
            validated.append(resolved)

        return validated

    def _build_docker_run_cmd(
        self,
        job_dir: str,
        inner_cmd: list[str],
        *,
        interactive: bool = False,
        read_only_work: bool = False,
        extra_ro_mounts: list[tuple[str, str]] | None = None,
    ) -> list[str]:
        """Build a hardened ephemeral `docker run` command for a single job directory."""
        work_mode = "ro" if read_only_work else "rw"
        host_job_dir = self._resolve_host_job_dir(job_dir)
        cmd: list[str] = ["docker", "run", "--rm"]
        if interactive:
            cmd.append("-i")
        cmd.extend([
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--pids-limit=64",
            f"--memory={settings.sandbox_memory_gb}g",
            "--user", "65534:65534",
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=512m",
        ])
        if os.path.exists("/dev/kfd"):
            cmd.append("--device=/dev/kfd")
        if os.path.exists("/dev/dri"):
            cmd.append("--device=/dev/dri")
        if os.path.exists("/dev/kfd") or os.path.exists("/dev/dri"):
            cmd.append("--group-add=video")
        for host_src, container_dst in (extra_ro_mounts or []):
            cmd.extend(["-v", f"{host_src}:{container_dst}:ro"])
        cmd.extend([
            "-v", f"{host_job_dir}:/work:{work_mode}",
            "-w", "/work",
            self.image,
            *inner_cmd,
        ])
        return cmd

    async def _kill_process_group(self, proc: asyncio.subprocess.Process) -> None:
        """Kill a timed-out subprocess's process group cleanly and reap it."""
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        try:
            await proc.wait()
        except ProcessLookupError:
            pass

    # ============================================================
    # Ephemeral Docker-mode compile/run
    # ============================================================

    async def compile(
        self,
        hip_source: str,
        filename: str = "translated.hip",
        include_dirs: list[str] | None = None,
        hip_platform: str | None = None,
        allowed_include_roots: Sequence[str | Path] | None = None,
    ) -> CompileResult:
        """Compile HIP source inside an isolated ephemeral Docker container."""
        filename = _sanitize_filename(filename)
        validated_includes = self._validate_include_dirs(
            include_dirs, allowed_include_roots=allowed_include_roots
        )

        if not self.is_available():
            msg = f"Sandbox container '{self.container}' not running."
            if self._allow_stub():
                logger.warning(f"STUB SANDBOX MODE: {msg}")
                return CompileResult(success=False, errors=f"[STUB MODE] {msg}", compile_time_ms=0)
            logger.error(msg)
            return CompileResult(success=False, errors=msg)

        job_id = uuid.uuid4().hex[:8]
        job_dir = self._create_job_dir()
        src_path = os.path.join(job_dir, filename)
        bin_name = f"{job_id}_out"
        bin_path = os.path.join(job_dir, bin_name)
        compile_succeeded = False
        start = time.time()

        try:
            os.chmod(job_dir, 0o1777)
            await asyncio.to_thread(Path(src_path).write_text, hip_source)
            os.chmod(src_path, 0o644)

            platform = (hip_platform or settings.hip_platform or "amd").strip().lower()
            linker_flags = _detect_linker_flags(hip_source)
            extra_ro_mounts: list[tuple[str, str]] = []
            include_flags: list[str] = []
            for idx, resolved_inc in enumerate(validated_includes):
                container_inc = f"/work_inc_{idx}"
                extra_ro_mounts.append((self._resolve_host_job_dir(str(resolved_inc)), container_inc))
                include_flags.extend(["-I", container_inc])

            if platform == "nvidia":
                compiler_flags = ["-O2", *include_flags, *linker_flags]
                inner_cmd = [
                    "env",
                    "HIP_PLATFORM=nvidia",
                    "hipcc",
                    f"/work/{filename}",
                    "-o",
                    f"/work/{bin_name}",
                    *compiler_flags,
                ]
            else:
                arch_flag = f"--offload-arch={settings.pytorch_rocm_arch}"
                compiler_flags = ["-O2", arch_flag, *include_flags, *linker_flags]
                inner_cmd = [
                    "hipcc",
                    f"/work/{filename}",
                    "-o",
                    f"/work/{bin_name}",
                    *compiler_flags,
                ]
            compile_cmd = self._build_docker_run_cmd(
                job_dir,
                inner_cmd,
                interactive=False,
                read_only_work=False,
                extra_ro_mounts=extra_ro_mounts,
            )

            proc = await asyncio.create_subprocess_exec(
                *compile_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            try:
                _stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=settings.sandbox_timeout
                )
            except TimeoutError:
                await self._kill_process_group(proc)
                return CompileResult(
                    success=False,
                    errors=f"Compile timeout after {settings.sandbox_timeout}s",
                    compile_time_ms=settings.sandbox_timeout * 1000,
                )

            compile_time_ms = int((time.time() - start) * 1000)
            attestation = await self.collect_attestation_async()
            stderr_text = stderr.decode(errors="replace") if stderr else ""
            diagnostics = _parse_diagnostics(stderr_text)

            if proc.returncode == 0:
                compile_succeeded = True
                return CompileResult(
                    success=True,
                    warnings=_extract_warnings(stderr_text),
                    diagnostics=diagnostics,
                    binary_path=bin_path,
                    compile_time_ms=compile_time_ms,
                    compiler_version=attestation.get("hipcc_version"),
                    compiler_flags=compiler_flags,
                )

            return CompileResult(
                success=False,
                errors=stderr_text.strip() or "Unknown compile error",
                diagnostics=diagnostics,
                compile_time_ms=compile_time_ms,
                compiler_version=attestation.get("hipcc_version"),
                compiler_flags=compiler_flags,
            )

        except (OSError, subprocess.SubprocessError) as e:
            logger.exception(f"Compile exception: {e}")
            return CompileResult(success=False, errors=f"Compile exception: {e}")
        finally:
            self._cleanup_files(src_path)
            if not compile_succeeded:
                shutil.rmtree(job_dir, ignore_errors=True)

    async def run(
        self,
        binary_path: str,
        inputs: dict[str, Any],
        timeout: int | None = None,
    ) -> RunResult:
        """Run a compiled binary inside an isolated ephemeral Docker container."""
        if not self.is_available():
            msg = f"Sandbox container '{self.container}' not running."
            if self._allow_stub():
                return RunResult(success=False, stderr=f"[STUB MODE] {msg}", runtime_ms=0)
            return RunResult(success=False, stderr=msg)

        try:
            bin_p = Path(binary_path)
            bin_name = _sanitize_filename(bin_p.name)
            job_dir = str(bin_p.parent)
            if not job_dir or job_dir == "/" or str(bin_p) == job_dir:
                return RunResult(success=False, stderr=f"Unsafe binary path rejected: {binary_path}")
        except ValueError as e:
            return RunResult(success=False, stderr=str(e))

        timeout = timeout or settings.sandbox_timeout
        start = time.time()

        try:
            run_cmd = self._build_docker_run_cmd(
                job_dir, [f"/work/{bin_name}"], interactive=True, read_only_work=True
            )
            proc = await asyncio.create_subprocess_exec(
                *run_cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )

            input_json = json.dumps(inputs).encode()
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(input=input_json),
                    timeout=timeout,
                )
            except TimeoutError:
                await self._kill_process_group(proc)
                return RunResult(
                    success=False,
                    stderr=f"Runtime timeout after {timeout}s",
                    runtime_ms=timeout * 1000,
                )

            runtime_ms = int((time.time() - start) * 1000)

            if proc.returncode == 0:
                outputs = self._parse_output(stdout.decode(errors="replace"))
                return RunResult(
                    success=True,
                    outputs=outputs,
                    runtime_ms=runtime_ms,
                    exit_code=proc.returncode,
                )

            return RunResult(
                success=False,
                stderr=stderr.decode(errors="replace") or "Unknown runtime error",
                runtime_ms=runtime_ms,
                exit_code=proc.returncode,
            )

        except (OSError, subprocess.SubprocessError) as e:
            logger.exception(f"Run exception: {e}")
            return RunResult(success=False, stderr=str(e))

    # ============================================================
    # Direct-mode compile/run (disabled unless ALLOW_UNSAFE_LOCAL_EXEC=true)
    # ============================================================

    async def compile_direct(
        self,
        hip_source: str,
        filename: str = "translated.hip",
        include_dirs: list[str] | None = None,
        hip_platform: str | None = None,
        allowed_include_roots: Sequence[str | Path] | None = None,
    ) -> CompileResult:
        """Compile directly using local hipcc. Requires ALLOW_UNSAFE_LOCAL_EXEC=true."""
        if not self._allow_unsafe_local_exec():
            msg = (
                "Direct local execution is disabled. "
                "Set ALLOW_UNSAFE_LOCAL_EXEC=true to enable compile_direct()."
            )
            logger.warning(msg)
            return CompileResult(success=False, errors=msg)

        filename = _sanitize_filename(filename)
        validated_includes = self._validate_include_dirs(
            include_dirs, allowed_include_roots=allowed_include_roots
        )
        job_id = uuid.uuid4().hex[:8]
        job_dir = self._create_job_dir()
        src_path = os.path.join(job_dir, f"{job_id}_{filename}")
        bin_path = os.path.join(job_dir, f"{job_id}_out")
        compile_succeeded = False
        start = time.time()
        timeout = settings.sandbox_timeout

        try:
            await asyncio.to_thread(Path(src_path).write_text, hip_source)

            platform = (hip_platform or settings.hip_platform or "amd").strip().lower()
            linker_flags = _detect_linker_flags(hip_source)
            include_flags: list[str] = []
            for resolved_inc in validated_includes:
                include_flags.extend(["-I", str(resolved_inc)])

            if platform == "nvidia":
                compiler_flags = ["-O2", *include_flags, *linker_flags, "-Wno-unused-result"]
                exec_env = {**os.environ, "HIP_PLATFORM": "nvidia"}
            else:
                arch_flag = f"--offload-arch={settings.pytorch_rocm_arch}"
                compiler_flags = ["-O2", arch_flag, *include_flags, *linker_flags, "-Wno-unused-result"]
                exec_env = None

            try:
                proc = await asyncio.create_subprocess_exec(
                    "hipcc",
                    src_path,
                    "-o",
                    bin_path,
                    *compiler_flags,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=exec_env,
                    start_new_session=True,
                )
            except (FileNotFoundError, PermissionError) as e:
                return CompileResult(
                    success=False,
                    errors=f"hipcc unavailable — not running inside ROCm container ({e})",
                )

            try:
                _stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except TimeoutError:
                await self._kill_process_group(proc)
                return CompileResult(
                    success=False,
                    errors=f"Compile timeout after {timeout}s",
                    compile_time_ms=timeout * 1000,
                )

            compile_time_ms = int((time.time() - start) * 1000)
            attestation = await self.collect_attestation_async()
            stderr_text = stderr.decode(errors="replace") if stderr else ""
            diagnostics = _parse_diagnostics(stderr_text)

            if proc.returncode == 0 and os.path.exists(bin_path):
                compile_succeeded = True
                return CompileResult(
                    success=True,
                    warnings=_extract_warnings(stderr_text),
                    diagnostics=diagnostics,
                    binary_path=bin_path,
                    compile_time_ms=compile_time_ms,
                    compiler_version=attestation.get("hipcc_version"),
                    compiler_flags=compiler_flags,
                )

            return CompileResult(
                success=False,
                errors=stderr_text.strip() or "Compile failed or binary not created",
                diagnostics=diagnostics,
                compile_time_ms=compile_time_ms,
                compiler_version=attestation.get("hipcc_version"),
                compiler_flags=compiler_flags,
            )

        except OSError as e:
            return CompileResult(success=False, errors=f"Failed to write source: {e}")
        finally:
            self._cleanup_files(src_path)
            if not compile_succeeded:
                shutil.rmtree(job_dir, ignore_errors=True)

    async def run_direct(
        self,
        binary_path: str,
        inputs: dict[str, Any],
        timeout: int | None = None,
    ) -> RunResult:
        """Run binary directly on host. Requires ALLOW_UNSAFE_LOCAL_EXEC=true."""
        if not self._allow_unsafe_local_exec():
            msg = (
                "Direct local execution is disabled. "
                "Set ALLOW_UNSAFE_LOCAL_EXEC=true to enable run_direct()."
            )
            logger.warning(msg)
            return RunResult(success=False, stderr=msg)

        timeout = timeout or settings.sandbox_timeout
        start = time.time()

        try:
            proc = await asyncio.create_subprocess_exec(
                binary_path,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except (FileNotFoundError, PermissionError):
            return RunResult(
                success=False,
                stderr=f"Binary not executable or not found: {binary_path}",
            )

        input_json = json.dumps(inputs).encode()
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=input_json),
                timeout=timeout,
            )
        except TimeoutError:
            await self._kill_process_group(proc)
            return RunResult(
                success=False,
                stderr=f"Runtime timeout after {timeout}s",
                runtime_ms=timeout * 1000,
            )

        runtime_ms = int((time.time() - start) * 1000)

        if proc.returncode == 0:
            outputs = self._parse_output(stdout.decode(errors="replace"))
            return RunResult(
                success=True,
                outputs=outputs,
                runtime_ms=runtime_ms,
                exit_code=proc.returncode,
            )

        return RunResult(
            success=False,
            stderr=stderr.decode(errors="replace") or "Unknown runtime error",
            runtime_ms=runtime_ms,
            exit_code=proc.returncode,
        )

    # ============================================================
    # Diff
    # ============================================================

    def diff(
        self,
        actual: dict[str, Any],
        baseline: dict[str, Any],
        threshold: float = 1e-5,
        baseline_source: str = "analytical",
    ) -> DiffResult:
        """Numerically diff actual outputs against baseline.

        Rejects booleans, NaN, Inf, and -Inf immediately. Supports upper-bound
        keys (e.g., `max_error`) and excludes non-deterministic timing keys
        (e.g., `kernel_time_ms`) from strict `1e-5` equality.
        """
        import numpy as np

        if not baseline:
            return DiffResult(
                success=False,
                threshold=threshold,
                mismatched_keys=["__no_baseline__"],
                baseline_source=baseline_source,
            )

        max_err = 0.0
        mse_sum = 0.0
        n_total = 0
        mismatched: list[str] = []

        for key, base_val in baseline.items():
            if key in _TIMING_KEYS:
                if key in actual:
                    t_val = actual[key]
                    if isinstance(t_val, bool) or (
                        _is_numeric_scalar(t_val) and not math.isfinite(float(t_val))
                    ):
                        mismatched.append(key)
                continue

            if key not in actual:
                mismatched.append(key)
                continue

            actual_val = actual[key]

            if isinstance(base_val, bool) or isinstance(actual_val, bool):
                mismatched.append(key)
                continue

            if (
                key in _UPPER_BOUND_KEYS
                and _is_numeric_scalar(base_val)
                and _is_numeric_scalar(actual_val)
            ):
                base_num = float(base_val)
                actual_num = float(actual_val)
                if not math.isfinite(base_num) or not math.isfinite(actual_num) or actual_num < 0:
                    mismatched.append(key)
                    continue
                allowed_bound = max(base_num, float(threshold))
                if actual_num > allowed_bound:
                    mismatched.append(key)
                    err = actual_num
                else:
                    err = 0.0
                max_err = max(max_err, err)
                mse_sum += err ** 2
                n_total += 1
                continue

            if _is_numeric_scalar(base_val) and _is_numeric_scalar(actual_val):
                base_num = float(base_val)
                actual_num = float(actual_val)
                if not math.isfinite(base_num) or not math.isfinite(actual_num):
                    mismatched.append(key)
                    continue
                err = abs(base_num - actual_num)
                if not math.isfinite(err):
                    mismatched.append(key)
                    continue
                max_err = max(max_err, err)
                mse_sum += err ** 2
                n_total += 1

            elif isinstance(base_val, list) and isinstance(actual_val, list):
                if _contains_bool(base_val) or _contains_bool(actual_val):
                    mismatched.append(key)
                    continue
                try:
                    base_arr = np.array(base_val, dtype=float).flatten()
                    actual_arr = np.array(actual_val, dtype=float).flatten()
                    if base_arr.shape != actual_arr.shape:
                        mismatched.append(key)
                        continue
                    if not np.all(np.isfinite(base_arr)) or not np.all(np.isfinite(actual_arr)):
                        mismatched.append(key)
                        continue
                    diff_arr = np.abs(base_arr - actual_arr)
                    if not np.all(np.isfinite(diff_arr)):
                        mismatched.append(key)
                        continue
                    if diff_arr.size > 0:
                        max_err = max(max_err, float(diff_arr.max()))
                        mse_sum += float((diff_arr ** 2).sum())
                        n_total += int(diff_arr.size)
                except (ValueError, TypeError):
                    if base_val != actual_val:
                        mismatched.append(key)
            else:
                if str(base_val) != str(actual_val):
                    mismatched.append(key)

        mse = mse_sum / n_total if n_total > 0 else 0.0
        # If no numeric values were compared AND no mismatches, it's a vacuous pass.
        # Treat as failure to avoid "empty outputs = validated" false positives.
        if n_total == 0 and not mismatched:
            success = False
            mismatched = ["__no_numeric_comparison__"]
        elif not math.isfinite(max_err) or not math.isfinite(mse):
            success = False
        else:
            success = max_err < threshold and len(mismatched) == 0

        logger.debug(
            f"Diff: success={success}, max_err={max_err:.2e}, mse={mse:.2e}, "
            f"mismatched={mismatched}, baseline_source={baseline_source}"
        )

        return DiffResult(
            success=success,
            max_abs_error=max_err if n_total > 0 and math.isfinite(max_err) else None,
            mse=mse if n_total > 0 and math.isfinite(mse) else None,
            threshold=threshold,
            mismatched_keys=mismatched,
            baseline_source=baseline_source,
        )

    # ============================================================
    # Output parsing
    # ============================================================

    def _parse_output(self, stdout: str) -> dict[str, Any]:
        """Parse binary stdout into a dict of outputs.

        Strategy:
        1. Extract JSON between ===OUTPUT_BEGIN=== / ===OUTPUT_END=== markers.
        2. Fall back to parsing the whole stdout as JSON.
        3. Fall back to raw_stdout dict (truncated) — never returns empty.
        """
        if self.OUTPUT_BEGIN_MARKER in stdout and self.OUTPUT_END_MARKER in stdout:
            try:
                begin_idx = stdout.index(self.OUTPUT_BEGIN_MARKER) + len(self.OUTPUT_BEGIN_MARKER)
                end_idx = stdout.index(self.OUTPUT_END_MARKER)
                json_str = stdout[begin_idx:end_idx].strip()
                return json.loads(json_str)
            except (ValueError, json.JSONDecodeError) as e:
                logger.warning(f"Failed to parse output between markers: {e}")

        try:
            return json.loads(stdout)
        except json.JSONDecodeError:
            pass

        logger.warning("No structured output found — using raw_stdout fallback.")
        return {"raw_stdout": stdout[:2000]}

    # ============================================================
    # Internal helpers
    # ============================================================

    async def _exec(self, args: list[str], stdin: str | None = None) -> tuple[bytes, bytes]:
        """Execute an argument list in the sandbox container via docker exec (no shell)."""
        if not args:
            raise ValueError("args must be a non-empty list")
        full_cmd = ["docker", "exec"]
        if stdin is not None:
            full_cmd.append("-i")
        full_cmd.extend([self.container, *args])
        proc = await asyncio.create_subprocess_exec(
            *full_cmd,
            stdin=asyncio.subprocess.PIPE if stdin is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            return await asyncio.wait_for(
                proc.communicate(input=stdin.encode() if stdin is not None else None),
                timeout=settings.sandbox_timeout,
            )
        except TimeoutError:
            await self._kill_process_group(proc)
            raise

    def _cleanup_files(self, *paths: str) -> None:
        """Remove temp files and empty crossfire_job_* temp dirs silently."""
        for p in paths:
            try:
                if not p:
                    continue
                path_obj = Path(p)
                if path_obj.is_dir():
                    shutil.rmtree(path_obj, ignore_errors=True)
                elif path_obj.exists():
                    path_obj.unlink(missing_ok=True)
                    parent = path_obj.parent
                    if parent.name.startswith("crossfire_job_"):
                        try:
                            if not any(parent.iterdir()):
                                parent.rmdir()
                        except OSError:
                            pass
            except OSError:
                pass

    async def cleanup(self, job_id: str) -> None:
        """Clean up temporary files/directories for a job."""
        safe_id = _sanitize_filename(job_id)
        tmp_root = Path(tempfile.gettempdir())
        for job_dir in tmp_root.glob(f"crossfire_job_{safe_id}*"):
            if job_dir.is_dir():
                shutil.rmtree(job_dir, ignore_errors=True)
        if self.is_available():
            try:
                await self._exec(["find", "/workspace", "-maxdepth", "1", "-name", f"{safe_id}_*", "-delete"])
            except (OSError, TimeoutError) as e:
                logger.debug(f"Sandbox cleanup failed for {job_id}: {e}")
