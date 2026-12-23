"""
Repository-level CUDA→ROCm migration planner.

Analyzes a repository structure, detects CUDA features, classifies
files by migration strategy, and produces a MigrationPlan.
"""
from __future__ import annotations

import heapq
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from crossfire.schemas import MigrationPlan

# ============================================================
# Capability matrix — which CUDA features CROSSFIRE supports
# ============================================================

SUPPORTED_LIBRARIES = {
    "cuda_runtime": "hip_runtime",
    "cublas": "hipblas",
    "cufft": "hipfft",
    "curand": "hiprand",
    "cub": "rocprim",
    "thrust": "thrust",  # thrust is available on ROCm
}

BLOCKED_LIBRARIES = {
    "cudnn": "miopen (API differences — requires semantic repair)",
    "nccl": "rccl (API compatible but requires rebuild)",
    "nvrtc": "hiprtc (partial support)",
    "cutlass": "no direct ROCm equivalent (blocked)",
}

SUPPORTED_PATTERNS = {
    "kernel_launch",
    "shared_memory",
    "warp_shuffle",
    "streams",
    "events",
    "atomics",
    "cuda_runtime_api",
}

BLOCKED_PATTERNS = {
    "inline_ptx": "PTX assembly is NVIDIA-specific — no ROCm equivalent",
    "cuda_graphics_interop": "Graphics interop requires OpenGL/Vulkan rewrite",
    "cuobjdump": "NVIDIA toolchain only",
    "nvcc_intrinsics": "NVIDIA-specific intrinsics (e.g., __nv_*)",
}


@dataclass
class FileInventory:
    """Inventory of a single source file."""
    path: Path
    language: str  # "cuda", "cpp", "header", "cmake", "make", "python"
    lines: int = 0
    cuda_libraries: set[str] = field(default_factory=set)
    cuda_patterns: set[str] = field(default_factory=set)
    includes: list[str] = field(default_factory=list)
    risk_items: list[dict] = field(default_factory=list)
    supported: bool = True
    block_reason: str | None = None


def detect_language(path: Path) -> str:
    """Detect file language from extension."""
    ext = path.suffix.lower()
    if ext in (".cu", ".cuh"):
        return "cuda"
    if ext in (".cpp", ".cc", ".cxx", ".c"):
        return "cpp"
    if ext in (".hpp", ".hh", ".hxx", ".h"):
        return "header"
    if ext == ".py":
        return "python"
    if path.name.lower() == "cmakelists.txt":
        return "cmake"
    if path.name.lower() in ("makefile", "gnumakefile"):
        return "make"
    return "unknown"


def analyze_cuda_file(path: Path, content: str) -> FileInventory:
    """Analyze a CUDA file for libraries, patterns, and risks."""
    inv = FileInventory(path=path, language="cuda", lines=len(content.splitlines()))

    # Detect CUDA libraries from #include directives
    lib_patterns = {
        "cuda_runtime": r"#include\s*[<\"].*cuda_runtime",
        "cublas": r"#include\s*[<\"].*cublas",
        "cufft": r"#include\s*[<\"].*cufft",
        "curand": r"#include\s*[<\"].*curand",
        "cudnn": r"#include\s*[<\"].*cudnn",
        "nccl": r"#include\s*[<\"].*nccl",
        "cub": r"#include\s*[<\"].*cub",
        "thrust": r"#include\s*[<\"].*thrust",
        "cutlass": r"#include\s*[<\"].*cutlass",
    }
    for lib, pattern in lib_patterns.items():
        if re.search(pattern, content):
            inv.cuda_libraries.add(lib)

    # Detect CUDA patterns
    if re.search(r"__global__\s+", content):
        inv.cuda_patterns.add("kernel_launch")
    if re.search(r"__shared__\s+", content):
        inv.cuda_patterns.add("shared_memory")
    if re.search(r"__shfl|warpSync|__activemask", content):
        inv.cuda_patterns.add("warp_shuffle")
    if re.search(r"cudaStream", content):
        inv.cuda_patterns.add("streams")
    if re.search(r"cudaEvent", content):
        inv.cuda_patterns.add("events")
    if re.search(r"atomicAdd|atomicSub|atomicExch|atomicCAS", content):
        inv.cuda_patterns.add("atomics")

    # Detect blocked patterns
    if re.search(r"asm\s*\(\s*\".*?ptx", content, re.IGNORECASE):
        inv.cuda_patterns.add("inline_ptx")
        inv.risk_items.append({
            "type": "inline_ptx",
            "file": str(path),
            "line": _find_line_number(content, r"asm\s*\(\s*\""),
            "severity": "high",
        })
    if re.search(r"cudaGraphics", content):
        inv.cuda_patterns.add("cuda_graphics_interop")
        inv.risk_items.append({
            "type": "cuda_graphics_interop",
            "file": str(path),
            "line": _find_line_number(content, r"cudaGraphics"),
            "severity": "high",
        })

    # Detect warp-size assumptions (32 on NVIDIA, 64 on AMD)
    if re.search(r"\b32\b.*warp|warp.*\b32\b", content, re.IGNORECASE):
        inv.risk_items.append({
            "type": "warp_size_assumption",
            "file": str(path),
            "line": _find_line_number(content, r"warp.*32|32.*warp"),
            "severity": "medium",
        })

    # Extract #include directives
    for m in re.finditer(r"#include\s*[<\"]([^>\"]+)[>\"]", content):
        inv.includes.append(m.group(1))

    # Check capability matrix
    for lib in inv.cuda_libraries:
        if lib in BLOCKED_LIBRARIES:
            inv.supported = False
            inv.block_reason = BLOCKED_LIBRARIES[lib]

    for pattern in inv.cuda_patterns:
        if pattern in BLOCKED_PATTERNS:
            inv.supported = False
            inv.block_reason = BLOCKED_PATTERNS[pattern]

    return inv


def _find_line_number(content: str, pattern: str) -> int:
    """Find the first line number matching a pattern (1-indexed)."""
    for i, line in enumerate(content.splitlines(), 1):
        if re.search(pattern, line):
            return i
    return 0


# ============================================================
# Repository inventory
# ============================================================

def inventory_repository(repo_path: Path) -> list[FileInventory]:
    """Walk a repository and produce a FileInventory for each relevant file."""
    inventory: list[FileInventory] = []

    relevant_exts = {".cu", ".cuh", ".cpp", ".cc", ".cxx", ".c",
                     ".hpp", ".hh", ".hxx", ".h", ".py"}
    relevant_names = {"CMakeLists.txt", "Makefile", "GNUmakefile"}

    _ignored_dirs = {"build", "vendor", "node_modules", "__pycache__"}
    repo_root = repo_path.resolve()
    candidate_paths: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(repo_root, followlinks=False):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".")
            and d not in _ignored_dirs
            and not (Path(dirpath) / d).is_symlink()
        )
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            candidate_paths.append(Path(dirpath) / fname)

    for path in candidate_paths:
        if path.is_symlink() or not path.is_file():
            continue
        try:
            if not path.resolve().is_relative_to(repo_root):
                continue
        except OSError:
            continue

        if path.suffix.lower() in relevant_exts or path.name in relevant_names:
            language = detect_language(path)
            try:
                content = path.read_text(errors="replace")
            except OSError:
                continue

            if language == "cuda":
                inv = analyze_cuda_file(path, content)
            else:
                inv = FileInventory(path=path, language=language, lines=len(content.splitlines()))

            inventory.append(inv)

    return inventory


# ============================================================
# Planner
# ============================================================

def plan_migration(repo_path: Path) -> MigrationPlan:
    """
    Produce a MigrationPlan for a repository — BEFORE any code is modified.

    The plan classifies each file as:
      - mechanical (hipify-clang will handle it)
      - semantic_repair (hipify + LLM repair)
      - blocked (unsupported construct)
    """
    inventory = inventory_repository(repo_path)

    cuda_files = [f for f in inventory if f.language == "cuda"]
    libraries: set[str] = set()
    for f in cuda_files:
        libraries.update(f.cuda_libraries)

    risk_items: list[dict] = []
    blocked_count = 0
    mechanical_count = 0
    semantic_repair_count = 0

    for f in cuda_files:
        risk_items.extend(f.risk_items)
        if not f.supported:
            blocked_count += 1
        elif f.risk_items:
            semantic_repair_count += 1
        else:
            mechanical_count += 1

    supported = blocked_count == 0
    block_reason = None
    if not supported:
        blocked_files = [f for f in cuda_files if not f.supported]
        block_reason = "; ".join(
            f"{f.path.name}: {f.block_reason}" for f in blocked_files[:3]
        )

    return MigrationPlan(
        total_files=len(inventory),
        cuda_translation_units=len(cuda_files),
        libraries=sorted(libraries),
        risk_items=risk_items[:20],  # cap for display
        strategy_counts={
            "mechanical": mechanical_count,
            "semantic_repair": semantic_repair_count,
            "blocked": blocked_count,
        },
        supported=supported,
        block_reason=block_reason,
    )


# ============================================================
# Patch manager
# ============================================================

def generate_unified_diff(original: str, modified: str, filename: str = "file") -> str:
    """Generate a unified diff between original and modified source."""
    import difflib
    original_lines = original.splitlines(keepends=True)
    modified_lines = modified.splitlines(keepends=True)
    diff = difflib.unified_diff(
        original_lines, modified_lines,
        fromfile=f"a/{filename}", tofile=f"b/{filename}",
    )
    return "".join(diff)


def generate_patch_bundle(changes: list[dict[str, str]]) -> str:
    """
    Generate a git-style patch bundle from a list of changes.

    Args:
        changes: List of {"filename": str, "original": str, "modified": str}

    Returns:
        Unified diff text suitable for `git apply`.
    """
    patches = []
    for change in changes:
        diff = generate_unified_diff(
            change.get("original", ""),
            change.get("modified", ""),
            change.get("filename", "file"),
        )
        if diff.strip():
            patches.append(diff)
    return "\n".join(patches)


# ============================================================
# Multi-file include dependency DAG
# ============================================================

_LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_DAG_EXTS = {".cu", ".cuh", ".h", ".hpp", ".hh", ".hxx"}


def _is_safe_repo_file(path: Path, repo_root: Path) -> bool:
    """Return True if path is a regular file inside repo_root (no escaping symlink)."""
    if path.is_symlink():
        try:
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(repo_root):
                return False
        except OSError:
            return False
    try:
        return path.is_file() and path.resolve().is_relative_to(repo_root)
    except OSError:
        return False


def resolve_dependency_dag(repo_path: Path) -> list[dict[str, Any]]:
    """Resolve local ``#include "..."`` dependencies into a topological DAG.

    Returns ordered entries for each ``.cu`` translation unit with its direct
    local dependencies and the unique ``include_dirs`` needed for ``-I`` flags.
    """
    repo_root = repo_path.resolve()
    files: dict[str, Path] = {}

    _ignored_dirs = {"build", "vendor", "node_modules", "__pycache__"}
    for dirpath, dirnames, filenames in os.walk(repo_root, followlinks=False):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".")
            and d not in _ignored_dirs
            and not (Path(dirpath) / d).is_symlink()
        )
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            path = Path(dirpath) / fname
            if path.suffix.lower() in _DAG_EXTS and _is_safe_repo_file(path, repo_root):
                rel = path.relative_to(repo_root).as_posix()
                files[rel] = path

    deps: dict[str, set[str]] = {rel: set() for rel in files}
    rdeps: dict[str, set[str]] = {rel: set() for rel in files}

    for rel, path in files.items():
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in _LOCAL_INCLUDE_RE.finditer(content):
            inc_target = match.group(1)
            for candidate in (
                (path.parent / inc_target).resolve(),
                (repo_root / inc_target).resolve(),
            ):
                if not candidate.is_relative_to(repo_root):
                    continue
                cand_rel = candidate.relative_to(repo_root).as_posix()
                if cand_rel in files and cand_rel != rel:
                    deps[rel].add(cand_rel)
                    rdeps[cand_rel].add(rel)
                    break

    # Kahn's topological sort with deterministic lexicographical tie-breaking
    in_degree = {rel: len(deps[rel]) for rel in files}
    heap = [rel for rel, deg in in_degree.items() if deg == 0]
    heapq.heapify(heap)
    topo_order: list[str] = []

    while heap:
        node = heapq.heappop(heap)
        topo_order.append(node)
        for dependent in sorted(rdeps[node]):
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                heapq.heappush(heap, dependent)

    # Append any cycle participants deterministically so nothing is silently dropped
    if len(topo_order) < len(files):
        seen = set(topo_order)
        for rel in sorted(files):
            if rel not in seen:
                topo_order.append(rel)

    # Transitive include directory collection per .cu translation unit
    def _collect_transitive_deps(start: str) -> set[str]:
        visited: set[str] = set()
        stack = list(deps[start])
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(deps.get(cur, ()))
        return visited

    ordered_units: list[dict[str, Any]] = []
    for rel in topo_order:
        if not rel.endswith(".cu"):
            continue
        trans = _collect_transitive_deps(rel)
        inc_dirs: list[str] = []
        seen_dirs: set[str] = set()
        # Always include repo root + file parent if any local header is referenced
        candidate_dirs = [files[rel].parent] + [files[d].parent for d in sorted(trans)]
        if trans:
            candidate_dirs.append(repo_root)
        for d in candidate_dirs:
            d_str = str(d.resolve())
            if d_str not in seen_dirs:
                seen_dirs.add(d_str)
                inc_dirs.append(d_str)
        ordered_units.append(
            {
                "path": rel,
                "filename": files[rel].name,
                "dependencies": sorted(trans),
                "include_dirs": inc_dirs,
            }
        )

    return ordered_units
