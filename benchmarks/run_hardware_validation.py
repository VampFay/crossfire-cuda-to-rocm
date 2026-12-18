"""One-command ROCm hardware validation runner for ``samples/cuda/*.cu``.

Collects GPU/ROCm/hipcc attestation, ports each CUDA sample via HIPIFY (or the
full Crossfire agent when ``--use-agent`` is specified), compiles and executes
each kernel in ``SandboxClient``, compares against ``samples/baselines/``, and
writes ``benchmarks/hardware_validation_results.json``.

Usage (on an AMD Instinct MI300X or Radeon RX 7900 XTX ROCm host):
    python benchmarks/run_hardware_validation.py --arch gfx942
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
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


async def _validate_samples(
    *,
    samples_dir: Path,
    arch: str,
    use_agent: bool,
    allow_stub: bool,
    hip_platform: str,
) -> dict[str, Any]:
    """Run compilation, execution, and baseline diffing across all CUDA samples."""
    from crossfire.agents.graph import run_agent
    from crossfire.cli import _run_verify
    from crossfire.config import settings
    from crossfire.migration.hipify_adapter import hipify_file
    from crossfire.sandbox.compiler import SandboxClient

    os.environ["PYTORCH_ROCM_ARCH"] = arch
    settings.pytorch_rocm_arch = arch

    sandbox = SandboxClient()
    attestation = await sandbox.collect_attestation_async()

    sandbox_ready = sandbox.is_available() or sandbox.is_direct_mode()
    if not sandbox_ready and not allow_stub:
        raise RuntimeError(
            "ROCm sandbox or direct hipcc toolchain is unavailable. Run this script "
            "with the crossfire-sandbox Docker container running (or ALLOW_UNSAFE_LOCAL_EXEC=true "
            "on a ROCm host), or pass --allow-stub for dry-run verification."
        )

    cu_files = sorted(samples_dir.glob("*.cu"))
    results: list[dict[str, Any]] = []
    started = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="crossfire_hw_val_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for cu_path in cu_files:
            cuda_source = cu_path.read_text(encoding="utf-8", errors="replace")
            if use_agent:
                agent_res = await run_agent(
                    job_id=f"hw-{cu_path.stem}",
                    cuda_source=cuda_source,
                    filename=cu_path.name,
                )
                diff = agent_res.diff
                compile_res = agent_res.compile
                run_res = agent_res.run
                results.append({
                    "sample": cu_path.name,
                    "compile_success": bool(compile_res and compile_res.success),
                    "execution_success": bool(run_res and run_res.success),
                    "differentially_verified": bool(diff and diff.success),
                    "verification_level": agent_res.verification_level.value,
                    "max_abs_err": diff.max_abs_error if diff else None,
                    "kernel_latency_ms": run_res.runtime_ms if run_res else None,
                    "errors": agent_res.error or (compile_res.errors if compile_res else None),
                })
                continue

            hip_code = await hipify_file(cuda_source, cu_path.name)
            if not hip_code:
                results.append({
                    "sample": cu_path.name,
                    "compile_success": False,
                    "execution_success": False,
                    "differentially_verified": False,
                    "verification_level": "failed",
                    "max_abs_err": None,
                    "kernel_latency_ms": None,
                    "errors": "HIPIFY translation produced empty output.",
                })
                continue

            hip_path = tmp_root / f"{cu_path.stem}.hip"
            hip_path.write_text(hip_code, encoding="utf-8")

            baseline_file = samples_dir.parent / "baselines" / f"{cu_path.stem}_outputs.json"
            payload, _ok = await _run_verify(
                hip_path,
                str(baseline_file) if baseline_file.is_file() else None,
                arch,
                hip_platform=hip_platform,
            )
            diff_obj = payload.get("diff") or {}
            run_obj = payload.get("run") or {}
            comp_obj = payload.get("compile") or {}
            results.append({
                "sample": cu_path.name,
                "compile_success": bool(payload.get("compile_success")),
                "execution_success": bool(payload.get("execution_success")),
                "differentially_verified": bool(payload.get("differentially_verified")),
                "verification_level": payload.get("verification_level", "failed"),
                "max_abs_err": diff_obj.get("max_abs_error"),
                "kernel_latency_ms": run_obj.get("runtime_ms"),
                "errors": comp_obj.get("errors") or run_obj.get("stderr"),
            })

    total_time = round(time.perf_counter() - started, 3)
    compiled_count = sum(1 for r in results if r["compile_success"])
    executed_count = sum(1 for r in results if r["execution_success"])
    verified_count = sum(1 for r in results if r["differentially_verified"])

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "environment": {
            "gpu_model": attestation.get("gpu_model") or "unknown",
            "gfx_arch": attestation.get("architecture") or arch,
            "rocm_version": attestation.get("rocm_version") or "unknown",
            "hipcc_version": attestation.get("hipcc_version") or "unknown",
            "stub_mode": bool(attestation.get("stub_mode", True)),
            "hip_platform": hip_platform,
        },
        "summary": {
            "total_samples": len(results),
            "compiled": compiled_count,
            "executed": executed_count,
            "differentially_verified": verified_count,
            "total_time_seconds": total_time,
        },
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Crossfire samples on real ROCm hardware.")
    parser.add_argument(
        "--samples-dir",
        default=str(REPO_ROOT / "samples" / "cuda"),
        help="Path to CUDA sample files (default: samples/cuda)",
    )
    parser.add_argument(
        "--arch",
        default=os.environ.get("PYTORCH_ROCM_ARCH", "gfx942"),
        help="Target AMD GFX architecture (default: gfx942)",
    )
    parser.add_argument(
        "--hip-platform",
        choices=("amd", "nvidia"),
        default="amd",
        help="HIP_PLATFORM target (default: amd)",
    )
    parser.add_argument(
        "--use-agent",
        action="store_true",
        help="Run the full LLM repair agent loop instead of HIPIFY + verify",
    )
    parser.add_argument(
        "--allow-stub",
        action="store_true",
        help="Allow running even when ROCm sandbox / hipcc is unavailable",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "benchmarks" / "hardware_validation_results.json"),
        help="Output JSON path (default: benchmarks/hardware_validation_results.json)",
    )
    args = parser.parse_args(argv)

    if args.allow_stub:
        os.environ["ALLOW_STUB_SANDBOX"] = "true"

    try:
        report = asyncio.run(
            _validate_samples(
                samples_dir=Path(args.samples_dir),
                arch=args.arch,
                use_agent=args.use_agent,
                allow_stub=args.allow_stub,
                hip_platform=args.hip_platform,
            )
        )
    except RuntimeError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    env = report["environment"]
    print(
        f"Hardware Validation ({env['gpu_model']}, {env['gfx_arch']}, "
        f"ROCm {env['rocm_version']}): compiled={s['compiled']}/{s['total_samples']}, "
        f"executed={s['executed']}/{s['total_samples']}, "
        f"verified={s['differentially_verified']}/{s['total_samples']} -> {out_path}"
    )
    return 0 if s["differentially_verified"] == s["total_samples"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
