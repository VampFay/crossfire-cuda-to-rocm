"""
HIPIFY adapter — deterministic CUDA-to-HIP translation.

Two-tier approach:
  1. Try hipify-clang (AST-based, most accurate) — needs CUDA headers
  2. Fallback to regex_hipify (deterministic regex swaps) — always works

The LLM is only invoked when BOTH methods fail to produce compilable code.
This is more reliable than asking an LLM to rewrite CUDA
from scratch.
"""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
import tempfile
from pathlib import Path

from loguru import logger


def _find_hipify_candidates() -> list[str]:
    """Return available hipify binaries in preference order (hipify-clang, then hipify-perl)."""
    candidates: list[str] = []
    for tool in ["hipify-clang", "hipify-perl"]:
        path = shutil.which(tool)
        if path and path not in candidates:
            candidates.append(path)
    for fallback in [
        "/opt/rocm/bin/hipify-clang",
        "/opt/rocm/hipify/bin/hipify-clang",
        "/opt/rocm/bin/hipify-perl",
        "/opt/rocm/hipify/bin/hipify-perl",
    ]:
        if os.path.exists(fallback) and os.access(fallback, os.X_OK) and fallback not in candidates:
            candidates.append(fallback)
    return candidates


def _find_hipify() -> str | None:
    """Find hipify-clang or hipify-perl on PATH."""
    candidates = _find_hipify_candidates()
    return candidates[0] if candidates else None


async def hipify_file(cuda_source: str, filename: str = "input.cu") -> str | None:
    """
    Translate CUDA to HIP deterministically.

    Tries hipify-clang first (AST-based), then hipify-perl if available,
    then falls back to regex_hipify. Only returns None if all fail.

    Returns:
        HIP source code, or None if all methods failed.
    """
    candidates = _find_hipify_candidates()
    # Preserve compatibility if a caller/test monkeypatches _find_hipify directly
    primary = _find_hipify()
    if primary and primary not in candidates:
        candidates.insert(0, primary)

    for hipify_bin in candidates:
        result = await _try_hipify_clang(hipify_bin, cuda_source, filename)
        if result is not None:
            logger.info(f"HIPIFY: {Path(hipify_bin).name} succeeded")
            return result
        logger.warning(f"HIPIFY: {Path(hipify_bin).name} failed, trying next fallback")

    if not candidates:
        logger.debug("HIPIFY: neither hipify-clang nor hipify-perl on PATH, using regex fallback")

    # Fallback: regex_hipify (always works, no CUDA headers needed)
    try:
        result = regex_hipify(cuda_source)
        if result and result.strip():
            logger.info(
                f"HIPIFY: regex_hipify succeeded ({len(cuda_source)} → {len(result)} chars)"
            )
            return result
    except (ValueError, RuntimeError) as e:
        logger.warning(f"HIPIFY: regex_hipify failed: {e}")

    return None


async def _try_hipify_clang(
    hipify_bin: str, cuda_source: str, filename: str
) -> str | None:
    """Try hipify-clang. Returns HIP source or None on failure."""
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(filename).name)[:128] or "input.cu"
    with tempfile.TemporaryDirectory(prefix="crossfire_hipify_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        in_path = tmp_dir / safe_name
        out_path = tmp_dir / f"hipified.{Path(safe_name).with_suffix('.hip').name}"

        try:
            in_path.write_text(cuda_source, encoding="utf-8")
        except OSError as e:
            logger.warning(f"HIPIFY: failed to write temp file: {e}")
            return None

        proc = None
        try:
            is_clang = "hipify-clang" in Path(hipify_bin).name
            if is_clang:
                cmd = [
                    hipify_bin,
                    str(in_path),
                    "-o", str(out_path),
                ]
            else:
                cmd = [hipify_bin, str(in_path)]

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)

            if proc.returncode != 0:
                err = stderr.decode(errors="replace")[:500]
                logger.warning(f"HIPIFY: {Path(hipify_bin).name} failed (rc={proc.returncode}): {err}")
                return None

            if is_clang:
                if out_path.exists():
                    hip_source = out_path.read_text(encoding="utf-8", errors="replace")
                else:
                    logger.warning("HIPIFY: output file not created")
                    return None
            else:
                hip_source = stdout.decode(errors="replace")

            if not hip_source.strip():
                logger.warning("HIPIFY: produced empty output")
                return None

            # Ensure hip runtime include is present
            if "#include <hip/hip_runtime.h>" not in hip_source:
                if "#include <cuda_runtime.h>" in hip_source:
                    hip_source = hip_source.replace(
                        "#include <cuda_runtime.h>",
                        "#include <hip/hip_runtime.h>",
                    )
                elif "#include <cuda.h>" in hip_source:
                    hip_source = hip_source.replace(
                        "#include <cuda.h>",
                        "#include <hip/hip_runtime.h>",
                    )
                else:
                    hip_source = "#include <hip/hip_runtime.h>\n" + hip_source

            logger.info(
                f"HIPIFY: {Path(hipify_bin).name} success: {len(cuda_source)} → {len(hip_source)} chars"
            )
            return hip_source

        except TimeoutError:
            logger.warning(f"HIPIFY: {Path(hipify_bin).name} timed out (30s)")
            if proc is not None and proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    await proc.wait()
                except ProcessLookupError:
                    pass
            return None
        except OSError as e:
            logger.warning(f"HIPIFY: hipify-clang exception: {e}")
            return None


def hipify_available() -> bool:
    """Quick check if hipify is installed (or regex fallback is available)."""
    return True  # regex_hipify always available as fallback


# ============================================================
# Regex-based HIPIFY fallback (deterministic, no CUDA headers needed)
# ============================================================

CUDA_HIP_SWAPS: list[tuple[str, str]] = [
    # Headers
    ("#include <cuda_runtime.h>", "#include <hip/hip_runtime.h>"),
    ("#include <cuda.h>", "#include <hip/hip_runtime.h>"),
    ("#include <cuda_runtime_api.h>", "#include <hip/hip_runtime_api.h>"),
    ("#include <cublas_v2.h>", "#include <hipblas/hipblas.h>"),
    ("#include <cublas.h>", "#include <hipblas/hipblas.h>"),
    ("#include <cufft.h>", "#include <hipfft/hipfft.h>"),
    ("#include <cufftw.h>", "#include <hipfft/hipfftw.h>"),
    ("#include <cudnn.h>", "#include <miopen/miopen.h>"),
    ("#include <curand.h>", "#include <hiprand/hiprand.h>"),
    ("#include <nvrtc.h>", "#include <hiprtc.h>"),

    # Runtime API
    ("cudaMalloc", "hipMalloc"),
    ("cudaFree", "hipFree"),
    ("cudaMemcpy", "hipMemcpy"),
    ("cudaMemset", "hipMemset"),
    ("cudaMallocManaged", "hipMallocManaged"),
    ("cudaDeviceSynchronize", "hipDeviceSynchronize"),
    ("cudaGetLastError", "hipGetLastError"),
    ("cudaError_t", "hipError_t"),
    ("cudaSuccess", "hipSuccess"),
    ("cudaErrorMemoryAllocation", "hipErrorMemoryAllocation"),

    # Streams & events
    ("cudaStreamCreate", "hipStreamCreate"),
    ("cudaStreamDestroy", "hipStreamDestroy"),
    ("cudaStreamSynchronize", "hipStreamSynchronize"),
    ("cudaStreamWaitEvent", "hipStreamWaitEvent"),
    ("cudaEventCreate", "hipEventCreate"),
    ("cudaEventDestroy", "hipEventDestroy"),
    ("cudaEventRecord", "hipEventRecord"),
    ("cudaEventSynchronize", "hipEventSynchronize"),
    ("cudaEventElapsedTime", "hipEventElapsedTime"),

    # Device management
    ("cudaSetDevice", "hipSetDevice"),
    ("cudaGetDevice", "hipGetDevice"),
    ("cudaGetDeviceCount", "hipGetDeviceCount"),
    ("cudaGetDeviceProperties", "hipGetDeviceProperties"),
    ("cudaDeviceReset", "hipDeviceReset"),
    ("cudaDeviceGetAttribute", "hipDeviceGetAttribute"),

    # Memory copy modes
    ("cudaMemcpyHostToDevice", "hipMemcpyHostToDevice"),
    ("cudaMemcpyDeviceToHost", "hipMemcpyDeviceToHost"),
    ("cudaMemcpyDeviceToDevice", "hipMemcpyDeviceToDevice"),

    # cuBLAS → hipBLAS
    ("cublasHandle_t", "hipblasHandle_t"),
    ("cublasCreate", "hipblasCreate"),
    ("cublasDestroy", "hipblasDestroy"),
    ("cublasSgemm", "hipblasSgemm"),
    ("cublasDgemm", "hipblasDgemm"),
    ("cublasGemmEx", "hipblasGemmEx"),
    ("cublasSetStream", "hipblasSetStream"),
    ("CUBLAS_OP_N", "HIPBLAS_OP_N"),
    ("CUBLAS_OP_T", "HIPBLAS_OP_T"),
    ("CUBLAS_OP_C", "HIPBLAS_OP_C"),
    ("CUBLAS_STATUS_SUCCESS", "HIPBLAS_STATUS_SUCCESS"),

    # cuFFT → hipFFT
    ("cufftHandle", "hipfftHandle"),
    ("cufftPlan1d", "hipfftPlan1d"),
    ("cufftPlan2d", "hipfftPlan2d"),
    ("cufftPlan3d", "hipfftPlan3d"),
    ("cufftExecC2C", "hipfftExecC2C"),
    ("cufftExecZ2Z", "hipfftExecZ2Z"),
    ("cufftDestroy", "hipfftDestroy"),
    ("CUFFT_C2C", "HIPFFT_C2C"),
    ("CUFFT_Z2Z", "HIPFFT_Z2Z"),

    # cuDNN → MIOpen (partial — semantics differ)
    ("cudnnHandle_t", "miopenHandle_t"),
    ("cudnnCreate", "miopenCreate"),
    ("cudnnDestroy", "miopenDestroy"),
    ("cudnnSetStream", "miopenSetStream"),

    # Types
    ("cudaDeviceProp_t", "hipDeviceProp_t"),
    ("cudaDeviceProp", "hipDeviceProp_t"),
    ("cudaResourceDesc", "hipResourceDesc"),
    ("cudaTextureDesc", "hipTextureDesc"),
    ("cudaTextureObject_t", "hipTextureObject_t"),
    ("cudaCreateTextureObject", "hipCreateTextureObject"),
    ("cudaDestroyTextureObject", "hipDestroyTextureObject"),
]


def _compile_swap_patterns(
    swaps: list[tuple[str, str]],
) -> tuple[list[tuple[str, str]], list[tuple[re.Pattern[str], str]]]:
    """Separate header swaps from identifier swaps compiled with word boundaries."""
    header_swaps: list[tuple[str, str]] = []
    identifier_patterns: list[tuple[re.Pattern[str], str]] = []
    for old, new in swaps:
        if old.startswith("#"):
            header_swaps.append((old, new))
        else:
            identifier_patterns.append((re.compile(rf"\b{re.escape(old)}\b"), new))
    return header_swaps, identifier_patterns


_HEADER_SWAPS, _IDENTIFIER_PATTERNS = _compile_swap_patterns(CUDA_HIP_SWAPS)


def regex_hipify(cuda_source: str) -> str:
    """Apply regex-based CUDA→HIP swaps. Always works, no CUDA headers needed.

    This is a deterministic mechanical translation that handles the most
    common CUDA patterns. It's NOT as accurate as AST-based hipify-clang
    but works reliably for standard CUDA code.
    """
    result = cuda_source
    for old, new in _HEADER_SWAPS:
        result = result.replace(old, new)
    for pattern, new in _IDENTIFIER_PATTERNS:
        result = pattern.sub(new, result)

    # Kernel launch syntax: kernel<<<blocks, threads>>>(args)
    # HIP supports <<<>>> natively — leave as-is. hipcc accepts it directly.
    return result
