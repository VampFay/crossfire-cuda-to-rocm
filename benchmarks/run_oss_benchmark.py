"""Reproducible 10-repository open-source CUDA benchmark for Crossfire.

Shallow-sparse-clones CUDA kernel directories from 10 major open-source CUDA
repositories into ``/tmp/crossfire-oss-bench`` (cleaned up automatically),
runs ``audit_path(..., target="cdna")`` and ``audit_path(..., target="rdna")``,
and outputs pinned commit SHAs, file counts, LOC, scan timings, rule/severity
breakdowns, and sample findings to ``benchmarks/oss_audit_results.json``.

Usage:
    python benchmarks/run_oss_benchmark.py
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crossfire.analyzers.wave64_auditor import (
    _TARGET_FILENAMES,
    _TARGET_SUFFIXES,
    audit_path,
)


@dataclass(frozen=True)
class RepoSpec:
    """Target open-source CUDA repository specification."""

    slug: str
    repo: str
    subdir: str
    fallback_repo: str | None = None
    fallback_subdir: str | None = None


OSS_REPOS: tuple[RepoSpec, ...] = (
    RepoSpec("llama-cpp", "ggml-org/llama.cpp", "ggml/src/ggml-cuda"),
    RepoSpec("flash-attention", "Dao-AILab/flash-attention", "csrc/flash_attn"),
    RepoSpec("bitsandbytes", "bitsandbytes-foundation/bitsandbytes", "csrc"),
    RepoSpec("faiss", "facebookresearch/faiss", "faiss/gpu"),
    RepoSpec("vllm", "vllm-project/vllm", "csrc"),
    RepoSpec("xformers", "facebookresearch/xformers", "xformers/csrc"),
    RepoSpec("torchvision", "pytorch/vision", "torchvision/csrc/ops/cuda"),
    RepoSpec("cutlass-examples", "NVIDIA/cutlass", "examples"),
    RepoSpec("cupy", "cupy/cupy", "cupy/_core/include"),
    RepoSpec(
        "whisper-cpp",
        "ggml-org/whisper.cpp",
        "ggml/src/ggml-cuda",
        fallback_repo="NVIDIA/cuda-samples",
        fallback_subdir="Samples/2_Concepts_and_Techniques",
    ),
)


def _git_sparse_clone(repo: str, subdir: str, dest: Path) -> str:
    """Shallow-sparse-clone ``repo`` checking out only ``subdir`` and return HEAD SHA."""
    if dest.exists():
        shutil.rmtree(dest)
    url = f"https://github.com/{repo}.git"
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            url,
            str(dest),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=240,
    )
    subprocess.run(
        ["git", "-C", str(dest), "sparse-checkout", "set", subdir],
        check=True,
        capture_output=True,
        text=True,
        timeout=240,
    )
    sha_proc = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return sha_proc.stdout.strip()


def _collect_stats(scan_root: Path) -> tuple[int, int]:
    """Count supported files and total lines of code under ``scan_root``."""
    resolved_root = scan_root.resolve()
    files = 0
    loc = 0
    for dirpath, dirnames, filenames in os.walk(scan_root, followlinks=False):
        dirnames[:] = sorted(dirnames)
        for fname in sorted(filenames):
            candidate = Path(dirpath) / fname
            if candidate.is_symlink():
                try:
                    resolved = candidate.resolve(strict=True)
                except OSError:
                    continue
                if not resolved.is_relative_to(resolved_root):
                    continue
            if fname in _TARGET_FILENAMES or candidate.suffix.lower() in _TARGET_SUFFIXES:
                files += 1
                try:
                    text = candidate.read_text(encoding="utf-8", errors="replace")
                    loc += text.count("\n") + (1 if text and not text.endswith("\n") else 0)
                except OSError:
                    continue
    return files, loc


def _summarize_findings(
    findings: list[Any], scan_root: Path, sample_limit: int = 15
) -> dict[str, Any]:
    """Summarize findings by rule, severity, and diverse representative samples."""
    by_rule = dict(Counter(f.rule_id for f in findings).most_common())
    by_severity = dict(Counter(f.severity for f in findings).most_common())
    resolved_root = scan_root.resolve()

    samples: list[dict[str, Any]] = []
    seen_rules: set[str] = set()
    # First pass: one representative finding per distinct rule_id
    for f in findings:
        if f.rule_id not in seen_rules:
            seen_rules.add(f.rule_id)
            rel = Path(f.file).resolve().relative_to(resolved_root).as_posix()
            samples.append({
                "file": rel,
                "line": f.line,
                "column": f.column,
                "rule_id": f.rule_id,
                "severity": f.severity,
                "snippet": f.snippet.strip()[:160],
            })
            if len(samples) >= sample_limit:
                break
    # Second pass: top-up to sample_limit
    if len(samples) < sample_limit:
        existing = {(s["file"], s["line"], s["rule_id"]) for s in samples}
        for f in findings:
            rel = Path(f.file).resolve().relative_to(resolved_root).as_posix()
            key = (rel, f.line, f.rule_id)
            if key in existing:
                continue
            existing.add(key)
            samples.append({
                "file": rel,
                "line": f.line,
                "column": f.column,
                "rule_id": f.rule_id,
                "severity": f.severity,
                "snippet": f.snippet.strip()[:160],
            })
            if len(samples) >= sample_limit:
                break

    return {
        "total_findings": len(findings),
        "by_rule": by_rule,
        "by_severity": by_severity,
        "samples": samples,
    }


def benchmark_repo(spec: RepoSpec, workdir: Path) -> dict[str, Any]:
    """Clone and benchmark one repository specification."""
    repo_name = spec.repo
    subdir = spec.subdir
    clone_dest = workdir / spec.slug
    sha = _git_sparse_clone(repo_name, subdir, clone_dest)
    scan_dir = clone_dest / subdir
    files, loc = _collect_stats(scan_dir)

    if files == 0 and spec.fallback_repo and spec.fallback_subdir:
        print(
            f"  [fallback] {repo_name}/{subdir} yielded 0 files; "
            f"using {spec.fallback_repo}/{spec.fallback_subdir}",
            flush=True,
        )
        repo_name = spec.fallback_repo
        subdir = spec.fallback_subdir
        sha = _git_sparse_clone(repo_name, subdir, clone_dest)
        scan_dir = clone_dest / subdir
        files, loc = _collect_stats(scan_dir)

    t0 = time.perf_counter()
    cdna_findings = audit_path(scan_dir, target="cdna")
    cdna_time = round(time.perf_counter() - t0, 3)

    t1 = time.perf_counter()
    rdna_findings = audit_path(scan_dir, target="rdna")
    rdna_time = round(time.perf_counter() - t1, 3)

    cdna_summary = _summarize_findings(cdna_findings, scan_dir)
    rdna_summary = _summarize_findings(rdna_findings, scan_dir)

    print(
        f"  [{repo_name}] {sha[:10]} | {files} files | {loc:,} LOC | "
        f"cdna={cdna_summary['total_findings']} ({cdna_time:.2f}s) | "
        f"rdna={rdna_summary['total_findings']} ({rdna_time:.2f}s)",
        flush=True,
    )

    return {
        "slug": spec.slug,
        "repo": repo_name,
        "repo_url": f"https://github.com/{repo_name}",
        "commit_sha": sha,
        "directory_scanned": subdir,
        "files_scanned": files,
        "total_loc": loc,
        "cdna": {
            "scan_time_seconds": cdna_time,
            **cdna_summary,
        },
        "rdna": {
            "scan_time_seconds": rdna_time,
            **rdna_summary,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 10-repo OSS CUDA sweep with Crossfire.")
    parser.add_argument(
        "--workdir",
        default="/tmp/crossfire-oss-bench",
        help="Temporary directory for sparse clones (cleaned up automatically)",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "benchmarks" / "oss_audit_results.json"),
        help="Output JSON path (default: benchmarks/oss_audit_results.json)",
    )
    parser.add_argument(
        "--keep-clones",
        action="store_true",
        help="Keep cloned repos in --workdir for manual inspection",
    )
    args = parser.parse_args(argv)

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    try:
        for idx, spec in enumerate(OSS_REPOS, start=1):
            print(f"[{idx}/{len(OSS_REPOS)}] Auditing {spec.repo} ({spec.subdir})...", flush=True)
            results.append(benchmark_repo(spec, workdir))
    finally:
        if not args.keep_clones and workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)

    total_files = sum(r["files_scanned"] for r in results)
    total_loc = sum(r["total_loc"] for r in results)
    total_cdna_time = round(sum(r["cdna"]["scan_time_seconds"] for r in results), 3)
    total_rdna_time = round(sum(r["rdna"]["scan_time_seconds"] for r in results), 3)
    total_cdna_findings = sum(r["cdna"]["total_findings"] for r in results)
    total_rdna_findings = sum(r["rdna"]["total_findings"] for r in results)

    cdna_rule_totals: Counter[str] = Counter()
    rdna_rule_totals: Counter[str] = Counter()
    for r in results:
        cdna_rule_totals.update(r["cdna"]["by_rule"])
        rdna_rule_totals.update(r["rdna"]["by_rule"])

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "repo_count": len(results),
        "totals": {
            "files_scanned": total_files,
            "total_loc": total_loc,
            "cdna_scan_time_seconds": total_cdna_time,
            "rdna_scan_time_seconds": total_rdna_time,
            "cdna_total_findings": total_cdna_findings,
            "rdna_total_findings": total_rdna_findings,
            "cdna_by_rule": dict(cdna_rule_totals.most_common()),
            "rdna_by_rule": dict(rdna_rule_totals.most_common()),
        },
        "repositories": results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nOSS Sweep Complete: {len(results)} repos | {total_files} files | "
        f"{total_loc:,} LOC | cdna={total_cdna_findings} ({total_cdna_time:.2f}s) | "
        f"rdna={total_rdna_findings} ({total_rdna_time:.2f}s) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
