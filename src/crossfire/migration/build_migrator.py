"""Build-system migration helpers for CMakeLists.txt and PyTorch setup.py.

Generates ``git apply``-ready unified diff patches and migration notes
without mutating repository files in-place.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from crossfire.migration.planner import generate_unified_diff

_CUDA_CMAKE_LIB_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcublas\b", re.IGNORECASE), "hip::hipblas"),
    (re.compile(r"\bcudnn\b", re.IGNORECASE), "MIOpen"),
    (re.compile(r"\bcufft\b", re.IGNORECASE), "hip::hipfft"),
    (re.compile(r"\bcurand\b", re.IGNORECASE), "hip::hiprand"),
    (re.compile(r"\bcusparse\b", re.IGNORECASE), "roc::rocsparse"),
    (re.compile(r"\bcusolver\b", re.IGNORECASE), "roc::rocsolver"),
    (re.compile(r"\bCUDA::cudart\b"), "hip::host"),
    (re.compile(r"\$\{CUDA_LIBRARIES\}"), "${HIP_LIBRARIES}"),
)


@dataclass
class BuildPatch:
    """Single build-file migration patch."""

    filename: str
    original: str
    modified: str
    patch: str
    notes: list[str] = field(default_factory=list)


@dataclass
class BuildMigrationResult:
    """Aggregated build-system patches and migration notes for a repository."""

    patches: list[BuildPatch] = field(default_factory=list)
    combined_patch: str = ""
    notes: list[str] = field(default_factory=list)


def migrate_cmake(content: str) -> tuple[str, list[str]]:
    """Transform a CUDA CMakeLists.txt toward HIP and return (modified, notes)."""
    modified = content
    notes: list[str] = []

    if re.search(r"find_package\s*\(\s*CUDA\b", modified, re.IGNORECASE):
        modified = re.sub(
            r"find_package\s*\(\s*CUDA[^)]*\)",
            "find_package(HIP REQUIRED)",
            modified,
            flags=re.IGNORECASE,
        )
        notes.append("Replaced find_package(CUDA) with find_package(HIP REQUIRED).")

    if re.search(r"enable_language\s*\(\s*CUDA\s*\)", modified, re.IGNORECASE):
        modified = re.sub(
            r"enable_language\s*\(\s*CUDA\s*\)",
            "enable_language(HIP)",
            modified,
            flags=re.IGNORECASE,
        )
        notes.append("Replaced enable_language(CUDA) with enable_language(HIP).")

    if re.search(r"project\s*\([^)]*\bCUDA\b[^)]*\)", modified, re.IGNORECASE):
        modified = re.sub(
            r"(project\s*\([^)]*)\bCUDA\b([^)]*\))",
            r"\1HIP\2",
            modified,
            flags=re.IGNORECASE,
        )
        notes.append("Updated project() language list from CUDA to HIP.")

    if re.search(r"\bcuda_add_executable\s*\(", modified, re.IGNORECASE):
        modified = re.sub(
            r"\bcuda_add_executable\s*\(",
            "hip_add_executable(",
            modified,
            flags=re.IGNORECASE,
        )
        notes.append("Converted cuda_add_executable() to hip_add_executable().")

    if re.search(r"\bcuda_add_library\s*\(", modified, re.IGNORECASE):
        modified = re.sub(
            r"\bcuda_add_library\s*\(",
            "hip_add_library(",
            modified,
            flags=re.IGNORECASE,
        )
        notes.append("Converted cuda_add_library() to hip_add_library().")

    if re.search(r"-arch=sm_\d+", modified):
        modified = re.sub(r"-arch=sm_\d+", "--offload-arch=gfx942", modified)
        notes.append("Replaced -arch=sm_* with --offload-arch=gfx942 (override via CMAKE_HIP_ARCHITECTURES).")

    for pattern, replacement in _CUDA_CMAKE_LIB_MAP:
        if pattern.search(modified):
            modified = pattern.sub(replacement, modified)
            notes.append(f"Mapped CUDA CMake library reference to {replacement}.")

    return modified, notes


def migrate_setup_py(content: str) -> tuple[str, list[str]]:
    """Annotate/update a PyTorch setup.py using CUDAExtension for ROCm."""
    modified = content
    notes: list[str] = []

    if "CUDAExtension" in modified:
        notes.append(
            "PyTorch ROCm builds accept CUDAExtension via automatic hipification, "
            "but verify torch.utils.cpp_extension.ROCM_HOME is detected and remove "
            "NVIDIA-only nvcc flags (e.g., -gencode, --use_fast_math, -Xptxas)."
        )
        if re.search(r"['\"]nvcc['\"]\s*:", modified):
            modified = re.sub(
                r"(['\"])nvcc\1(\s*:)",
                r"\1hipcc\1\2  # TODO(crossfire): verify ROCm hipcc flags",
                modified,
            )
            notes.append("Updated extra_compile_args key 'nvcc' -> 'hipcc'.")

    if re.search(r"-arch=sm_\d+", modified):
        modified = re.sub(r"-arch=sm_\d+", "--offload-arch=gfx942", modified)
        notes.append("Replaced -arch=sm_* in setup.py flags with --offload-arch=gfx942.")

    return modified, notes


def generate_build_patches(repo_path: Path) -> BuildMigrationResult:
    """Scan a repository for CMakeLists.txt and setup.py and build git-apply patches."""
    repo_root = repo_path.resolve()
    patches: list[BuildPatch] = []
    all_notes: list[str] = []

    for path in sorted(repo_root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        parts = path.relative_to(repo_root).parts
        if any(p.startswith(".") or p in {"build", "vendor", "node_modules", "__pycache__"} for p in parts):
            continue

        rel = path.relative_to(repo_root).as_posix()
        name_lower = path.name.lower()
        if name_lower != "cmakelists.txt" and name_lower != "setup.py":
            continue

        try:
            original = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        if name_lower == "cmakelists.txt":
            modified, notes = migrate_cmake(original)
        else:
            modified, notes = migrate_setup_py(original)

        all_notes.extend(f"{rel}: {n}" for n in notes)
        if modified != original:
            diff = generate_unified_diff(original, modified, filename=rel)
            if diff.strip():
                patches.append(
                    BuildPatch(
                        filename=rel,
                        original=original,
                        modified=modified,
                        patch=diff,
                        notes=notes,
                    )
                )

    combined = "\n".join(p.patch for p in patches)
    return BuildMigrationResult(patches=patches, combined_patch=combined, notes=all_notes)
