"""Frozen v1.0.1 out-of-sample 100-error precision audit sampler.

Shallow-sparse-clones 5 untouched public CUDA repositories (strictly excluding
llama.cpp, whisper.cpp, vllm, faiss, cutlass, flash-attention, bitsandbytes,
xformers, torchvision, and cupy), runs ``audit_path(..., target="cdna")`` using
frozen Crossfire v1.0.1 rules, and deterministically samples 100 ``error``
findings (20 per repo, with deterministic backfill if a repo has < 20 errors).

Each sampled finding includes ±25 lines of source context and the enclosing
preprocessor directive trace so every item can be hand-labeled TP/FP.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import crossfire
from crossfire.analyzers.wave64_auditor import audit_path

SEED = 20261224
TARGET_SAMPLE_SIZE = 100
PER_REPO_QUOTA = 20
CONTEXT_RADIUS = 25

_PP_RE = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif|else|endif)\b")


@dataclass(frozen=True)
class UntouchedRepo:
    slug: str
    repo: str
    subdir: str
    fallback_repo: str | None = None
    fallback_subdir: str | None = None


UNTOUCHED_REPOS: tuple[UntouchedRepo, ...] = (
    UntouchedRepo(
        "sglang",
        "sgl-project/sglang",
        "sgl-kernel/csrc",
        fallback_repo="NVIDIA/TensorRT-LLM",
        fallback_subdir="cpp/tensorrt_llm/kernels",
    ),
    UntouchedRepo(
        "deepspeed",
        "microsoft/DeepSpeed",
        "csrc",
    ),
    UntouchedRepo(
        "fbgemm",
        "pytorch/FBGEMM",
        "fbgemm_gpu/src",
    ),
    UntouchedRepo(
        "transformer-engine",
        "NVIDIA/TransformerEngine",
        "transformer_engine/common",
    ),
    UntouchedRepo(
        "instant-ngp",
        "NVlabs/instant-ngp",
        "src",
        fallback_repo="open-mmlab/mmcv",
        fallback_subdir="mmcv/ops/csrc/pytorch/cuda",
    ),
)


def _sparse_clone(repo: str, subdir: str, dest: Path) -> str:
    if dest.exists():
        shutil.rmtree(dest)
    url = f"https://github.com/{repo}.git"
    subprocess.run(
        ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dest)],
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
    sha = subprocess.check_output(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        text=True,
        timeout=30,
    ).strip()
    return sha


def _extract_context(file_path: Path, line_no: int) -> dict[str, Any]:
    lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    idx = max(0, line_no - 1)
    start = max(0, idx - CONTEXT_RADIUS)
    end = min(len(lines), idx + CONTEXT_RADIUS + 1)
    context_lines = [
        f"{'>>>' if i == idx else '   '} {i + 1:5d}: {lines[i]}"
        for i in range(start, end)
    ]
    # Track active #if stack up to line_no
    pp_stack: list[tuple[int, str]] = []
    for i in range(min(idx + 1, len(lines))):
        raw = lines[i]
        if not _PP_RE.match(raw):
            continue
        stripped = raw.strip()
        if stripped.startswith(("#if", "#ifdef", "#ifndef")):
            pp_stack.append((i + 1, stripped))
        elif stripped.startswith(("#elif", "#else")) and pp_stack:
            pp_stack[-1] = (i + 1, f"{pp_stack[-1][1]}  -->  {stripped}")
        elif stripped.startswith("#endif") and pp_stack:
            pp_stack.pop()
    return {
        "context": "\n".join(context_lines),
        "enclosing_pp": [f"L{ln}: {expr}" for ln, expr in pp_stack],
    }


def main() -> int:
    work_dir = Path("/tmp/crossfire-oos-audit-100")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    rng = random.Random(SEED)
    repo_meta: list[dict[str, Any]] = []
    pools: dict[str, list[dict[str, Any]]] = {}

    try:
        for spec in UNTOUCHED_REPOS:
            dest = work_dir / spec.slug
            used_repo, used_subdir = spec.repo, spec.subdir
            try:
                sha = _sparse_clone(used_repo, used_subdir, dest)
                scan_root = dest / used_subdir
                if not scan_root.exists():
                    raise FileNotFoundError(f"Missing {scan_root}")
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
                if not spec.fallback_repo or not spec.fallback_subdir:
                    print(f"[WARN] Skipping {spec.repo}: {exc}", file=sys.stderr)
                    continue
                used_repo, used_subdir = spec.fallback_repo, spec.fallback_subdir
                sha = _sparse_clone(used_repo, used_subdir, dest)
                scan_root = dest / used_subdir

            findings = audit_path(scan_root, target="cdna")
            errors = [f for f in findings if f.severity == "error"]
            print(
                f"[{spec.slug}] {used_repo}@{sha[:10]} ({used_subdir}): "
                f"{len(findings)} total, {len(errors)} errors"
            )
            repo_meta.append(
                {
                    "slug": spec.slug,
                    "repo": used_repo,
                    "commit_sha": sha,
                    "subdir": used_subdir,
                    "total_findings": len(findings),
                    "total_errors": len(errors),
                }
            )
            items: list[dict[str, Any]] = []
            for f in errors:
                abs_file = Path(f.file)
                if not abs_file.is_absolute():
                    abs_file = scan_root / f.file
                rel_file = str(abs_file.relative_to(dest))
                ctx = _extract_context(abs_file, f.line)
                items.append(
                    {
                        "slug": spec.slug,
                        "repo": used_repo,
                        "commit_sha": sha,
                        "file": rel_file,
                        "line": f.line,
                        "rule_id": f.rule_id,
                        "severity": f.severity,
                        "message": f.message,
                        "snippet": f.snippet,
                        "enclosing_pp": ctx["enclosing_pp"],
                        "context": ctx["context"],
                        "label": None,
                        "rationale": "",
                    }
                )
            rng.shuffle(items)
            pools[spec.slug] = items

        # Stratified selection: up to PER_REPO_QUOTA per repo, then backfill to 100
        selected: list[dict[str, Any]] = []
        leftovers: list[dict[str, Any]] = []
        for items in pools.values():
            take = min(PER_REPO_QUOTA, len(items))
            selected.extend(items[:take])
            leftovers.extend(items[take:])

        if len(selected) < TARGET_SAMPLE_SIZE:
            rng.shuffle(leftovers)
            need = TARGET_SAMPLE_SIZE - len(selected)
            selected.extend(leftovers[:need])

        selected = selected[:TARGET_SAMPLE_SIZE]
        for idx, item in enumerate(selected, start=1):
            item["sample_id"] = idx

        out_dir = REPO_ROOT / "benchmarks"
        out_json = out_dir / "oos_audit_sample_100.json"
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "crossfire_version": crossfire.__version__,
            "seed": SEED,
            "target": "cdna",
            "severity_filter": "error",
            "sample_size": len(selected),
            "repositories": repo_meta,
            "rule_counts_in_sample": dict(Counter(x["rule_id"] for x in selected).most_common()),
            "repo_counts_in_sample": dict(Counter(x["slug"] for x in selected).most_common()),
            "samples": selected,
        }
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {len(selected)} sampled errors -> {out_json}")
        print("By repo:", payload["repo_counts_in_sample"])
        print("By rule:", payload["rule_counts_in_sample"])
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
