"""Zero-GPU real AMD ROCm ``hipcc`` compile benchmark across ``samples/cuda/*.cu``.

Translates each sample CUDA kernel via Crossfire HIPIFY, runs Crossfire's Wave64
and CDNA static auditor, compiles the HIP source with real ``hipcc`` across target
offload architectures (e.g., ``gfx942`` MI300X and ``gfx1100`` RX 7900 XTX), and
records silent Wave64 hazards that compile cleanly with ``hipcc`` yet fail on CDNA.

Usage (inside a ROCm toolchain container or host with ``hipcc``):
    python benchmarks/run_hipcc_compile_benchmark.py --archs gfx942,gfx1100
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crossfire.analyzers.wave64_auditor import audit_source
from crossfire.migration.hipify_adapter import hipify_file

_OPTIONAL_LIB_TOKENS: tuple[str, ...] = (
    "hipblas.h",
    "rocblas",
    "miopen",
    "thrust/",
    "torch/extension.h",
    "cublas",
    "cudnn",
    "rocprim",
)
_MISSING_FILE_INDICATORS: tuple[str, ...] = (
    "file not found",
    "no such file",
    "fatal error",
    "cannot find",
)


def classify_compile_result(returncode: int, stderr: str) -> str:
    """Classify a ``hipcc`` compilation invocation outcome.

    Returns ``"compiled"`` when ``returncode == 0``, ``"missing_optional_lib"`` when
    a non-zero exit is due to a missing optional external library header, and
    ``"hipcc_error"`` for all other compiler or ISA failures.
    """
    if returncode == 0:
        return "compiled"
    lowered = (stderr or "").lower()
    if any(tok in lowered for tok in _OPTIONAL_LIB_TOKENS) and any(
        ind in lowered for ind in _MISSING_FILE_INDICATORS
    ):
        return "missing_optional_lib"
    return "hipcc_error"


def _detect_hipcc_path(explicit: str | None) -> str:
    """Resolve the ``hipcc`` executable path."""
    if explicit:
        return explicit
    return shutil.which("hipcc") or "/opt/rocm/bin/hipcc"


def _extract_error_excerpt(stderr_text: str, max_chars: int = 300) -> str:
    """Extract a concise compiler error excerpt prioritizing ``error:``/``fatal error:`` lines."""
    cleaned = (stderr_text or "").strip()
    if not cleaned:
        return ""
    lines = cleaned.splitlines()
    error_indices = [
        idx
        for idx, line in enumerate(lines)
        if "fatal error:" in line.lower() or "error:" in line.lower()
    ]
    if error_indices:
        first_idx = error_indices[0]
        excerpt = "\n".join(lines[first_idx:]).strip()
        return excerpt[:max_chars]
    return cleaned[:max_chars]


def _query_hipcc_version(hipcc_bin: str) -> str:
    """Query ``hipcc --version`` text."""
    proc = subprocess.run(
        [hipcc_bin, "--version"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    output = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode != 0 and not output:
        raise RuntimeError(f"Failed to execute `{hipcc_bin} --version` (exit {proc.returncode})")
    return output


async def _hipify_samples(cu_files: list[Path]) -> list[tuple[Path, str]]:
    """Translate each CUDA sample with HIPIFY before running hipcc compilation."""
    pairs: list[tuple[Path, str]] = []
    for cu_path in cu_files:
        cuda_source = cu_path.read_text(encoding="utf-8", errors="replace")
        hip_code = await hipify_file(cuda_source, cu_path.name)
        pairs.append((cu_path, hip_code or cuda_source))
    return pairs


def _run_benchmark(
    *,
    samples_dir: Path,
    archs: list[str],
    hipcc_bin: str,
) -> dict[str, Any]:
    """Run HIPIFY, static audit, and per-arch ``hipcc`` compilation across all samples."""
    hipcc_version = _query_hipcc_version(hipcc_bin)
    cu_files = sorted(samples_dir.glob("*.cu"))
    hipified_pairs = asyncio.run(_hipify_samples(cu_files))
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="crossfire_hipcc_bench_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for cu_path, hip_code in hipified_pairs:

            cdna_findings = audit_source(hip_code, filename=cu_path.name, target="cdna")
            rdna_findings = audit_source(hip_code, filename=cu_path.name, target="rdna")

            cdna_rule_ids = sorted({f.rule_id for f in cdna_findings})
            rdna_rule_ids = sorted({f.rule_id for f in rdna_findings})
            has_cdna_w64_error = any(
                f.rule_id.startswith("CF-W64-") and f.severity == "error"
                for f in cdna_findings
            )

            tmp_hip = tmp_root / f"{cu_path.stem}.hip"
            tmp_hip.write_text(hip_code, encoding="utf-8")

            arch_results: dict[str, dict[str, Any]] = {}
            for arch in archs:
                tmp_obj = tmp_root / f"{cu_path.stem}_{arch}.o"
                t0 = time.perf_counter()
                try:
                    proc = subprocess.run(
                        [
                            hipcc_bin,
                            "-c",
                            "-x",
                            "hip",
                            f"--offload-arch={arch}",
                            "-o",
                            str(tmp_obj),
                            str(tmp_hip),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    rc = proc.returncode
                    stderr_text = proc.stderr or ""
                except subprocess.TimeoutExpired:
                    rc = -1
                    stderr_text = "hipcc compile timeout after 60s"

                elapsed = round(time.perf_counter() - t0, 4)
                status = classify_compile_result(rc, stderr_text)
                error_excerpt = _extract_error_excerpt(stderr_text, max_chars=300) if rc != 0 else ""

                arch_results[arch] = {
                    "returncode": rc,
                    "status": status,
                    "compile_time_s": elapsed,
                    "error_excerpt": error_excerpt,
                }

            results.append(
                {
                    "sample": cu_path.name,
                    "audit": {
                        "cdna": {
                            "finding_count": len(cdna_findings),
                            "rule_ids": cdna_rule_ids,
                            "has_wave64_error": has_cdna_w64_error,
                        },
                        "rdna": {
                            "finding_count": len(rdna_findings),
                            "rule_ids": rdna_rule_ids,
                        },
                    },
                    "archs": arch_results,
                }
            )

    summary_by_arch: dict[str, dict[str, int]] = {}
    for arch in archs:
        statuses = [row["archs"][arch]["status"] for row in results]
        silent_w64 = 0
        if arch.startswith("gfx9"):
            silent_w64 = sum(
                1
                for row in results
                if row["archs"][arch]["returncode"] == 0
                and row["audit"]["cdna"]["has_wave64_error"]
            )
        summary_by_arch[arch] = {
            "total_samples": len(results),
            "compiled": sum(1 for s in statuses if s == "compiled"),
            "missing_optional_lib": sum(1 for s in statuses if s == "missing_optional_lib"),
            "hipcc_error": sum(1 for s in statuses if s == "hipcc_error"),
            "silent_wave64_hazards_compiled": silent_w64,
        }

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "environment": {
            "hipcc": hipcc_bin,
            "hipcc_version": hipcc_version,
            "samples_dir": str(samples_dir),
        },
        "archs": archs,
        "summary_by_arch": summary_by_arch,
        "results": results,
    }


def _format_markdown_summary(payload: dict[str, Any]) -> str:
    """Render a concise Markdown summary table for CI step summaries / stdout."""
    archs: list[str] = payload["archs"]
    lines = [
        "### ROCm `hipcc` Zero-GPU Compile Benchmark",
        "",
        f"- **Compiler:** `{payload['environment']['hipcc']}`",
        f"- **Targets:** {', '.join(f'`{a}`' for a in archs)}",
        "",
        "| Architecture | Total | Compiled | Missing Optional Lib | `hipcc` Error | Silent Wave64 Hazards Compiled |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arch in archs:
        s = payload["summary_by_arch"][arch]
        lines.append(
            f"| `{arch}` | {s['total_samples']} | {s['compiled']} | "
            f"{s['missing_optional_lib']} | {s['hipcc_error']} | "
            f"{s['silent_wave64_hazards_compiled']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile all samples/cuda/*.cu kernels with real ROCm hipcc across GFX archs."
    )
    parser.add_argument(
        "--samples-dir",
        default=str(REPO_ROOT / "samples" / "cuda"),
        help="Directory containing .cu sample files (default: samples/cuda)",
    )
    parser.add_argument(
        "--archs",
        default="gfx942,gfx1100",
        help="Comma-separated target AMD offload archs (default: gfx942,gfx1100)",
    )
    parser.add_argument(
        "--hipcc",
        default=None,
        help="Path to hipcc binary (default: auto-detected via PATH or /opt/rocm/bin/hipcc)",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "benchmarks" / "hipcc_compile_results.json"),
        help="Output JSON path (default: benchmarks/hipcc_compile_results.json)",
    )
    parser.add_argument(
        "--min-compiled",
        type=int,
        default=14,
        help="Minimum compiled sample count required per architecture (default: 14)",
    )
    args = parser.parse_args(argv)

    samples_dir = Path(args.samples_dir)
    if not samples_dir.is_dir():
        sys.stderr.write(f"Error: samples directory not found: {samples_dir}\n")
        return 2

    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    if not archs:
        sys.stderr.write("Error: at least one target architecture is required.\n")
        return 2

    hipcc_bin = _detect_hipcc_path(args.hipcc)
    try:
        payload = _run_benchmark(
            samples_dir=samples_dir,
            archs=archs,
            hipcc_bin=hipcc_bin,
        )
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.stderr.write(f"Error running hipcc compile benchmark: {exc}\n")
        return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    sys.stdout.write(_format_markdown_summary(payload))

    below_min = [
        f"{arch} ({payload['summary_by_arch'][arch]['compiled']} < {args.min_compiled})"
        for arch in archs
        if payload["summary_by_arch"][arch]["compiled"] < args.min_compiled
    ]
    if below_min:
        sys.stderr.write(
            f"Error: compiled count below --min-compiled threshold for: {', '.join(below_min)}\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
