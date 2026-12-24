"""Wave64 & HIP migration static auditor for CUDA codebases and build files.

Deterministic AST (tree-sitter when available) + regex rule engine that flags
NVIDIA Wave32 assumptions, inline PTX, Tensor Core intrinsics, CDNA texture
hazards, Hopper async copy/TMA, FP8 format mismatches, deprecated ROCm 7.x
macros, sub-warp cooperative groups, `__launch_bounds__` semantic differences,
CUDA-only library calls, and unsupported `nvcc` build flags.
"""
from __future__ import annotations

import fnmatch
import hashlib
import html
import json
import os
import re
import threading
import tomllib
from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal

Severity = Literal["error", "warning", "info"]
TargetArch = Literal["cdna", "rdna", "all"]

_VALID_TARGETS: frozenset[str] = frozenset({"cdna", "rdna", "all"})
_W64_CDNA_ONLY_RULES: frozenset[str] = frozenset({
    "CF-W64-001",
    "CF-W64-002",
    "CF-W64-003",
    "CF-W64-004",
    "CF-W64-005",
    "CF-W64-006",
})
_TARGET_SUFFIXES = frozenset({".cu", ".cuh", ".h", ".cpp"})
_TARGET_FILENAMES = frozenset({"CMakeLists.txt", "Makefile", "setup.py"})
_BUILD_FILENAMES = frozenset({"CMakeLists.txt", "Makefile", "setup.py"})
_BUILD_SUFFIXES = frozenset({".cmake", ".mk", ".py"})

_SARIF_SCHEMA = (
    "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/"
    "Schemata/sarif-schema-2.1.0.json"
)


@dataclass
class AuditFinding:
    """Single deterministic audit finding produced by the Wave64 auditor."""

    rule_id: str
    severity: Severity
    file: str
    line: int
    column: int
    snippet: str
    message: str
    suggestion: str


@dataclass
class AuditConfig:
    """Optional configuration loaded from ``crossfire.toml`` or ``[tool.crossfire]``."""

    target: TargetArch = "all"
    ignore: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)


_RULE_CATALOG: dict[str, dict[str, str]] = {
    "CF-W64-001": {
        "name": "HardcodedWarpSize32",
        "level": "error",
        "short": "Hardcoded Wave32 warp size assumption",
        "full": (
            "Hardcoding warp size 32 (mask 31, modulo 32, shift >> 5, or / 32) "
            "breaks on AMD CDNA Wave64 GPUs where warpSize is 64."
        ),
        "help": "Use `warpSize` dynamically instead of literal 32/31/5 in warp or lane math.",
    },
    "CF-W64-002": {
        "name": "Narrow32BitWarpMask",
        "level": "error",
        "short": "32-bit active mask (0xFFFFFFFF / ~0u / UINT_MAX) in warp primitive",
        "full": (
            "Passing a 32-bit mask (0xffffffff, ~0u, UINT_MAX) to __shfl_*_sync, "
            "__ballot_sync, __any_sync, __all_sync, or __activemask leaves lanes 32-63 "
            "inactive on Wave64."
        ),
        "help": "Use a 64-bit mask such as `0xFFFFFFFFFFFFFFFFULL` or `~0ULL` (or unmasked HIP variants).",
    },
    "CF-W64-003": {
        "name": "Truncated32BitBallotMask",
        "level": "error",
        "short": "32-bit integer stores 64-bit warp ballot/activemask result",
        "full": (
            "Storing __ballot, __ballot_sync, or __activemask in a 32-bit integer "
            "(uint32_t, unsigned int, unsigned) truncates lanes 32-63 on AMD Wave64."
        ),
        "help": "Store the mask in `uint64_t` or `unsigned long long`.",
    },
    "CF-W64-004": {
        "name": "WarpShuffleReductionStartsAt16",
        "level": "error",
        "short": "Warp-shuffle reduction starts at offset 16",
        "full": (
            "A warp-shuffle reduction starting at offset 16 skips the stride-32 "
            "exchange on Wave64 GPUs, producing wrong sums across lanes 32-63."
        ),
        "help": "Initialize the reduction offset to `warpSize / 2` instead of `16`.",
    },
    "CF-W64-005": {
        "name": "Narrow32BitIntrinsicOnBallotMask",
        "level": "error",
        "short": "32-bit bit-intrinsic (__popc/__ffs/__clz/__brev) on 64-bit ballot mask",
        "full": (
            "Calling 32-bit intrinsics (__popc, __ffs, __clz, __brev) on a "
            "__ballot, __ballot_sync, or __activemask result truncates upper lanes 32-63 on Wave64."
        ),
        "help": "Use 64-bit variants (`__popcll`, `__ffsll`, `__clzll`, `__brevll`) on ballot masks.",
    },
    "CF-W64-006": {
        "name": "Narrow32BitLaneBitShift",
        "level": "error",
        "short": "32-bit lane bit-shift (1 << lane / 1u << lane) overflows on Wave64",
        "full": (
            "Shifting a 32-bit literal (`1`, `1u`, `1U`) by a lane or thread index "
            "is undefined behavior when lane >= 32 on AMD Wave64 GPUs."
        ),
        "help": "Use a 64-bit literal (`1ULL << lane`) so lane shifts >= 32 remain valid.",
    },
    "CF-W64-007": {
        "name": "PartialSyncwarpMask",
        "level": "warning",
        "short": "Partial/non-full __syncwarp(mask) divergence semantics",
        "full": (
            "Passing a partial active mask to `__syncwarp(mask)` relies on NVIDIA Volta+ "
            "independent thread scheduling and has non-trivial divergence semantics on AMD SIMT."
        ),
        "help": "Ensure uniform wavefront convergence or refactor without partial `__syncwarp(mask)`.",
    },
    "CF-CDNA-001": {
        "name": "CDNAUnsupportedTextureOrImage",
        "level": "warning",
        "short": "Hardware texture/surface API unsupported on AMD CDNA GPUs",
        "full": (
            "AMD CDNA GPUs (MI200/MI300X) define `__HIP_NO_IMAGE_SUPPORT == 1` and lack "
            "hardware texture/surface units (`tex1D`, `tex2D`, `cudaTextureObject_t`, `surf2D*`)."
        ),
        "help": "Replace texture/surface reads with explicit global/shared buffer loads and manual bounds/interpolation.",
    },
    "CF-ARCH-001": {
        "name": "NvidiaOnlyAsyncCopyOrTMA",
        "level": "error",
        "short": "NVIDIA-only async copy or Hopper TMA primitive",
        "full": (
            "Primitives like `__pipeline_memcpy_async`, `cuda::memcpy_async`, `cp.async`, "
            "`CUtensorMap`, and `cuTensorMapEncodeTiled` have no direct AMD HIP equivalent."
        ),
        "help": "Replace with explicit async/cooperative global-to-LDS staging or rocWMMA/CK loads.",
    },
    "CF-FP8-001": {
        "name": "NvidiaFP8FormatDifference",
        "level": "warning",
        "short": "CUDA FP8 format (`e4m3`/`e5m2`) differs from MI300X FNUZ FP8",
        "full": (
            "NVIDIA `<cuda_fp8.h>` (`__nv_fp8_e4m3`, `__nv_fp8_e5m2`) uses OCP FP8 encodings "
            "while AMD MI300X (gfx942) uses E4M3FNUZ/E5M2FNUZ with different bias and NaN encodings."
        ),
        "help": "Use `<hip/hip_fp8.h>` and verify FP8 bias/NaN scaling for gfx942 FNUZ vs OCP FP8.",
    },
    "CF-ROCM-001": {
        "name": "DeprecatedWavefrontSizeMacro",
        "level": "warning",
        "short": "Deprecated __AMDGCN_WAVEFRONT_SIZE macro in ROCm 7.x / 10.x+",
        "full": (
            "`__AMDGCN_WAVEFRONT_SIZE` and `__AMDGCN_WAVEFRONT_SIZE__` are deprecated in "
            "ROCm 7.x / 10.x+ and evaluate incorrectly during host passes."
        ),
        "help": "Replace `__AMDGCN_WAVEFRONT_SIZE` with runtime `warpSize`.",
    },
    "CF-ATTR-001": {
        "name": "LaunchBoundsSecondArgSemantics",
        "level": "warning",
        "short": "__launch_bounds__ second-argument semantic difference on HIP",
        "full": (
            "In CUDA, the 2nd argument to __launch_bounds__(maxThreads, minBlocks) "
            "is minimum blocks per SM; in AMD HIP it specifies minimum waves per EU "
            "and can over-constrain VGPR allocation."
        ),
        "help": "Verify the 2nd argument for AMD CDNA wave occupancy or omit it if unneeded.",
    },
    "CF-PTX-001": {
        "name": "InlinePTXAssembly",
        "level": "error",
        "short": "Inline PTX assembly is incompatible with AMD ROCm",
        "full": (
            "Inline `asm` / `asm volatile` / `__asm__` blocks in CUDA kernels "
            "typically emit NVIDIA PTX instructions that cannot compile for AMDGPU."
        ),
        "help": "Replace inline PTX with portable HIP C++ or AMDGPU/LLVM builtins.",
    },
    "CF-WMMA-001": {
        "name": "NvidiaTensorCoreWMMA",
        "level": "error",
        "short": "NVIDIA Tensor Core WMMA/MMA construct requires rocWMMA or MFMA",
        "full": (
            "`nvcuda::wmma`, `<mma.h>`, and `mma.sync` target NVIDIA Tensor Cores "
            "and must be ported to AMD Matrix Cores."
        ),
        "help": "Migrate to `rocwmma::` (`<rocwmma/rocwmma.hpp>`) or `__builtin_amdgcn_mfma_*` intrinsics.",
    },
    "CF-CG-001": {
        "name": "SubWarpTiledPartition",
        "level": "warning",
        "short": "Sub-warp cooperative_groups::tiled_partition<32|16> portability warning",
        "full": (
            "`cooperative_groups::tiled_partition<32>` or `<16>` assumes sub-warp "
            "or Wave32 widths and requires validation on Wave64."
        ),
        "help": "Verify `tiled_partition` tile size assumptions or parameterize with `warpSize`.",
    },
    "CF-LIB-001": {
        "name": "CudaLibraryOrNvccFlagMigration",
        "level": "warning",
        "short": "CUDA library API or unsupported nvcc build flag requires HIP migration",
        "full": (
            "Detected a CUDA-specific library/type (cuDNN, cublasLt/TF32, cuFFT, cuRAND, "
            "NCCL, cudaResourceDesc) or an unsupported nvcc compiler flag."
        ),
        "help": "Migrate to the corresponding ROCm library/type or hipcc compiler flag.",
    },
}


# ============================================================
# Lazy tree-sitter & comment-masking helpers (zero hard deps)
# ============================================================

_ts_language = None
_ts_init_attempted = False
_ts_available = False
_ts_init_lock = threading.Lock()
_ts_thread_local = threading.local()


def _get_tree_sitter_parser():
    """Lazily initialize a thread-local tree-sitter C/C++ parser."""
    global _ts_language, _ts_init_attempted, _ts_available
    if not _ts_init_attempted:
        with _ts_init_lock:
            if not _ts_init_attempted:
                _ts_init_attempted = True
                try:
                    import tree_sitter
                    import tree_sitter_cpp as ts_cpp

                    _ts_language = tree_sitter.Language(ts_cpp.language())
                    _ts_available = True
                except (ImportError, OSError, RuntimeError, TypeError, ValueError):
                    _ts_language = None
                    _ts_available = False
    if not _ts_available or _ts_language is None:
        return None
    parser = getattr(_ts_thread_local, "parser", None)
    if parser is None:
        import tree_sitter

        parser = tree_sitter.Parser(_ts_language)
        _ts_thread_local.parser = parser
    return parser


class _LineIndex:
    """Maps UTF-8 byte offsets and string character offsets to 1-indexed (line, col)."""

    def __init__(self, source: str) -> None:
        self.lines: list[str] = source.split("\n")
        self.line_starts: list[int] = [0]
        for line in self.lines[:-1]:
            self.line_starts.append(self.line_starts[-1] + len(line) + 1)

    def from_char_offset(self, offset: int) -> tuple[int, int]:
        row = bisect_right(self.line_starts, offset) - 1
        row = max(0, min(row, len(self.lines) - 1))
        col = offset - self.line_starts[row] + 1
        return row + 1, max(1, col)

    def from_ts_point(self, point) -> tuple[int, int]:
        row = max(0, min(int(point.row), len(self.lines) - 1))
        byte_col = max(0, int(point.column))
        line_bytes = self.lines[row].encode("utf-8")
        char_col = len(line_bytes[:byte_col].decode("utf-8", errors="replace")) + 1
        return row + 1, max(1, char_col)

    def snippet_at(self, line: int) -> str:
        idx = max(0, min(line - 1, len(self.lines) - 1))
        return self.lines[idx].rstrip("\r").strip()


_CPP_LEX_RE = re.compile(
    r"//[^\n]*"
    r"|/\*[\s\S]*?(?:\*/|\Z)"
    r'|R"([^()\\\n ]*)\([\s\S]*?(?:\)\1"|\Z)'
    r'|"(?:\\[\s\S]|[^"\\])*(?:"|\Z)'
    r"|'(?:\\[\s\S]|[^'\\])*(?:'|\Z)",
)
_NON_NEWLINE_RE = re.compile(r"[^\n]")


def _blank_preserving_newlines(match: re.Match[str]) -> str:
    token = match.group(0)
    if "\n" not in token:
        return " " * len(token)
    return _NON_NEWLINE_RE.sub(" ", token)


def _blank_comments_only(match: re.Match[str]) -> str:
    token = match.group(0)
    if token.startswith(("//", "/*")):
        if "\n" not in token:
            return " " * len(token)
        return _NON_NEWLINE_RE.sub(" ", token)
    return token


def _strip_cpp_comments_and_strings(source: str) -> str:
    """Replace comments and string/char literals with spaces while preserving newlines."""
    return _CPP_LEX_RE.sub(_blank_preserving_newlines, source)


def _mask_cpp_comments_only(source: str) -> str:
    """Replace C/C++ comments with spaces while preserving string literals and newlines."""
    return _CPP_LEX_RE.sub(_blank_comments_only, source)


def _mask_hash_comments(source: str) -> str:
    """Replace `# ...` comments in build files with spaces while keeping quoted flags."""
    out: list[str] = []
    n = len(source)
    i = 0
    in_quote: str | None = None
    while i < n:
        ch = source[i]
        if ch == "\n":
            in_quote = None
            out.append(ch)
            i += 1
            continue
        if in_quote is not None:
            out.append(ch)
            i += 1
            if ch == "\\" and i < n and source[i] != "\n":
                out.append(source[i])
                i += 1
                continue
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "#":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


# ============================================================
# Inline ignore comments & preprocessor / device-scope tracking
# ============================================================

_IGNORE_COMMENT_RE = re.compile(
    r"(?://|/\*)\s*crossfire-ignore(?:\s*:\s*([^\n*/]+))?"
)
_RULE_ID_TOKEN_RE = re.compile(r"\bCF-[A-Z0-9]+-\d+\b")


def _extract_suppressed_lines(source: str) -> dict[int, set[str] | None]:
    """Parse ``// crossfire-ignore`` comments into 1-indexed line -> rule filter."""
    suppressed: dict[int, set[str] | None] = {}
    for lineno, line in enumerate(source.splitlines(), start=1):
        match = _IGNORE_COMMENT_RE.search(line)
        if not match:
            continue
        spec = match.group(1)
        if spec is None or not spec.strip():
            suppressed[lineno] = None  # suppress all rules on this line
        else:
            rule_ids = {rid.upper() for rid in _RULE_ID_TOKEN_RE.findall(spec.upper())}
            if rule_ids:
                existing = suppressed.get(lineno)
                if existing is None and lineno in suppressed:
                    continue
                merged = set(existing or set())
                merged.update(rule_ids)
                suppressed[lineno] = merged
            else:
                suppressed[lineno] = None
    return suppressed


_PP_DIRECTIVE_RE = re.compile(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$")
_HIP_GUARD_NAMES = (
    r"__HIP_PLATFORM_AMD__|__HIP_PLATFORM_HCC__|__HIP__|__HIPCC__|"
    r"GGML_USE_HIP|USE_ROCM|USE_AMD_ROCM|HAVE_HIP|WITH_HIP|"
    r"BNB_HIP|BUILD_HIP|C10_HIP|TORCH_USE_HIP|ENABLE_HIP"
)
_HIP_POS_MACRO_RE = re.compile(rf"\b(?:{_HIP_GUARD_NAMES})\b")
_HIP_NEG_EXPR_RE = re.compile(
    rf"!\s*(?:defined\s*\(\s*(?:{_HIP_GUARD_NAMES})\s*\)|(?:{_HIP_GUARD_NAMES})\b)"
)
_CDNA_GUARD_NAMES = r"__GFX9__|__gfx9\w*__|IS_CDNA\w*"
_CDNA_POS_MACRO_RE = re.compile(rf"\b(?:{_CDNA_GUARD_NAMES})\b")
_CDNA_NEG_EXPR_RE = re.compile(
    rf"!\s*(?:defined\s*\(\s*(?:{_CDNA_GUARD_NAMES})\s*\)|(?:{_CDNA_GUARD_NAMES})\b)"
)
_WAVE32_ONLY_EXPR_RE = re.compile(r"\b__AMDGCN_WAVEFRONT_SIZE(?:__)?\s*==\s*32[uU]?\b")
_WAVE64_ONLY_EXPR_RE = re.compile(r"\b__AMDGCN_WAVEFRONT_SIZE(?:__)?\s*==\s*64[uU]?\b")
_PRE_ROCM7_EXPR_RE = re.compile(
    r"\bROCM_VERSION_MAJOR\s*(?:<\s*7\b|<=\s*6\b|==\s*[1-6]\b)"
    r"|\bROCM_VERSION\s*<\s*70000\b"
    r"|\bHIP_VERSION_MAJOR\s*(?:<\s*7\b|<=\s*6\b|==\s*[1-6]\b)"
    r"|\bHIP_VERSION\s*<\s*70000000\b"
)
_ROCM7_PLUS_EXPR_RE = re.compile(
    r"\bROCM_VERSION_MAJOR\s*>=\s*7\b|\bROCM_VERSION\s*>=\s*70000\b"
    r"|\bHIP_VERSION_MAJOR\s*>=\s*7\b|\bHIP_VERSION\s*>=\s*70000000\b"
)
_CUDA_ONLY_MACRO_RE = re.compile(r"\b(?:__CUDA_ARCH__|__CUDACC__|__NVCC__)\b")
_CUDA_NEG_EXPR_RE = re.compile(
    r"!\s*(?:defined\s*\(\s*(?:__CUDA_ARCH__|__CUDACC__|__NVCC__)\s*\)|(?:__CUDA_ARCH__|__CUDACC__|__NVCC__)\b)"
)
_HIP_ALIAS_DEFINE_RE = re.compile(
    r"^\s*#\s*define\s+([A-Za-z_]\w*)\s+(?:hip|roc|miopen|rccl)\w*\b",
    re.MULTILINE | re.IGNORECASE,
)


def _classify_pp_condition(directive: str, rest: str) -> str:
    """Classify preprocessor condition as hip_pos, hip_neg, cuda_only, cdna_pos, cdna_neg, or other."""
    clean = _mask_cpp_comments_only(rest).strip()
    if directive == "ifdef":
        if _HIP_POS_MACRO_RE.search(clean):
            return "hip_pos"
        if _CDNA_POS_MACRO_RE.search(clean):
            return "cdna_pos"
        if _CUDA_ONLY_MACRO_RE.search(clean):
            return "cuda_only"
        return "other"
    if directive == "ifndef":
        if _HIP_POS_MACRO_RE.search(clean):
            return "hip_neg"
        if _CDNA_POS_MACRO_RE.search(clean):
            return "cdna_neg"
        if _CUDA_ONLY_MACRO_RE.search(clean):
            return "hip_pos"
        return "other"

    # `#if` or `#elif`
    if _HIP_NEG_EXPR_RE.search(clean):
        return "hip_neg"
    if _CUDA_NEG_EXPR_RE.search(clean):
        return "hip_pos"
    if _CDNA_NEG_EXPR_RE.search(clean) and not _HIP_POS_MACRO_RE.search(clean):
        return "cdna_neg"
    if _WAVE32_ONLY_EXPR_RE.search(clean):
        return "cdna_neg"
    if _WAVE64_ONLY_EXPR_RE.search(clean):
        return "cdna_pos"
    has_hip = bool(_HIP_POS_MACRO_RE.search(clean))
    has_cuda = bool(_CUDA_ONLY_MACRO_RE.search(clean))
    if has_hip and not has_cuda:
        return "hip_pos"
    if _CDNA_POS_MACRO_RE.search(clean) and not has_cuda:
        return "cdna_pos"
    if has_cuda and not has_hip:
        return "cuda_only"
    return "other"


def _find_cuda_only_lines(source: str, *, target: TargetArch = "all") -> set[int]:
    """Identify 1-indexed lines inside NVIDIA-only or non-target preprocessor branches.

    Tracks nested ``#ifdef __HIP_PLATFORM_AMD__``, project HIP guards
    (``USE_ROCM``, ``USE_AMD_ROCM``, ``BNB_HIP``, ``BUILD_HIP``, ``C10_HIP``),
    CDNA guards (``__GFX9__`` under ``--target cdna``), ``__CUDA_ARCH__``,
    ``#else``, and ``#endif`` blocks.
    """
    lines = source.split("\n")
    cuda_only: set[int] = set()
    # Stack entries: [kind, current_branch_is_cuda_only_or_excluded]
    stack: list[list[object]] = []
    skip_non_cdna = target in ("cdna", "all")

    i = 0
    n = len(lines)
    while i < n:
        start_lineno = i + 1
        raw_line = lines[i]
        stripped = raw_line.rstrip()
        combined = stripped
        end_i = i
        while combined.endswith("\\") and end_i + 1 < n:
            end_i += 1
            combined = combined[:-1] + " " + lines[end_i].rstrip()

        # Check active frames for lines spanning this directive
        if any(bool(frame[1]) for frame in stack):
            for ln in range(start_lineno, end_i + 2):
                cuda_only.add(ln)

        match = _PP_DIRECTIVE_RE.match(combined)
        if match:
            directive = match.group(1)
            rest = match.group(2)
            if directive in ("ifdef", "ifndef", "if"):
                kind = _classify_pp_condition(directive, rest)
                is_cuda = kind in ("hip_neg", "cuda_only") or (
                    kind == "cdna_neg" and skip_non_cdna
                )
                stack.append([kind, is_cuda])
            elif directive == "elif":
                if stack:
                    prev_kind = str(stack[-1][0])
                    kind = _classify_pp_condition("if", rest)
                    if kind == "hip_pos":
                        stack[-1] = ["hip_pos", False]
                    elif kind in ("hip_neg", "cuda_only"):
                        stack[-1][1] = True
                    elif kind == "cdna_pos":
                        stack[-1] = ["cdna_pos", False]
                    elif kind == "cdna_neg" and skip_non_cdna:
                        stack[-1] = ["cdna_neg", True]
                    elif prev_kind == "hip_pos" or (prev_kind == "cdna_pos" and skip_non_cdna):
                        stack[-1][1] = True
                    else:
                        stack[-1][1] = False
            elif directive == "else":
                if stack:
                    kind = str(stack[-1][0])
                    if kind == "hip_pos":
                        stack[-1][1] = True
                    elif kind in ("hip_neg", "cuda_only"):
                        stack[-1][1] = False
                    elif kind == "cdna_pos" and skip_non_cdna:
                        stack[-1][1] = True
                    elif kind == "cdna_neg" and skip_non_cdna:
                        stack[-1][1] = False
            elif directive == "endif" and stack:
                stack.pop()

        i = end_i + 1

    return cuda_only


def _find_pre_rocm7_lines(source: str) -> set[int]:
    """Identify 1-indexed lines explicitly guarded for ROCm < 7 compatibility."""
    lines = source.split("\n")
    guarded: set[int] = set()
    stack: list[list[object]] = []

    i = 0
    n = len(lines)
    while i < n:
        start_lineno = i + 1
        combined = lines[i].rstrip()
        end_i = i
        while combined.endswith("\\") and end_i + 1 < n:
            end_i += 1
            combined = combined[:-1] + " " + lines[end_i].rstrip()

        if any(bool(frame[1]) for frame in stack):
            for ln in range(start_lineno, end_i + 2):
                guarded.add(ln)

        match = _PP_DIRECTIVE_RE.match(combined)
        if match:
            directive = match.group(1)
            rest = _mask_cpp_comments_only(match.group(2)).strip()
            if directive in ("if", "ifdef", "ifndef"):
                if directive == "if" and _PRE_ROCM7_EXPR_RE.search(rest):
                    stack.append(["pre7", True])
                elif directive == "if" and _ROCM7_PLUS_EXPR_RE.search(rest):
                    stack.append(["rocm7plus", False])
                else:
                    stack.append(["other", False])
            elif directive == "elif" and stack:
                if _PRE_ROCM7_EXPR_RE.search(rest):
                    stack[-1] = ["pre7", True]
                elif _ROCM7_PLUS_EXPR_RE.search(rest):
                    stack[-1] = ["rocm7plus", False]
                else:
                    stack[-1] = ["other", False]
            elif directive == "else" and stack:
                kind = str(stack[-1][0])
                if kind == "pre7":
                    stack[-1][1] = False
                elif kind == "rocm7plus":
                    stack[-1][1] = True
            elif directive == "endif" and stack:
                stack.pop()

        i = end_i + 1

    return guarded


_DEVICE_FUNC_ATTR_RE = re.compile(r"\b(?:__global__|__device__)\b")
_GPU_IDENT_RE = re.compile(
    r"\b(?:threadIdx(?:\.[xyz])?|blockDim(?:\.[xyz])?|gridDim(?:\.[xyz])?|blockIdx(?:\.[xyz])?|"
    r"lane\w*|tid\w*|tidx|thid|warp\w*|wid|global_?id|local_?id|sub_?group\w*|"
    r"num_warps|nwarps|WARP_?SIZE|warpSize)\b",
    re.IGNORECASE,
)
_WARP_SIZE_GUARD_RE = re.compile(r"\bwarp_?[Ss]ize\s*(?:==|!=|>|<|>=|<=)")


def _find_device_scope_lines(
    source: str,
    code_only: str,
    *,
    parsed_tree: tuple[bytes, Any] | None = None,
) -> set[int]:
    """Return 1-indexed lines inside ``__global__`` or ``__device__`` functions."""
    device_lines: set[int] = set()

    # Pass 1: tree-sitter function_definition ranges
    if parsed_tree is not None:
        source_bytes, tree = parsed_tree
    else:
        parser = _get_tree_sitter_parser()
        if parser is not None:
            try:
                source_bytes = source.encode("utf-8")
                tree = parser.parse(source_bytes)
            except (UnicodeDecodeError, RuntimeError, TypeError, ValueError):
                source_bytes, tree = b"", None
        else:
            source_bytes, tree = b"", None

    if tree is not None:
        try:

            def _visit_fn(node) -> None:
                if node.type == "function_definition":
                    header_chunks: list[str] = []
                    for child in node.children:
                        if child.type == "compound_statement":
                            break
                        header_chunks.append(
                            source_bytes[child.start_byte:child.end_byte].decode(
                                "utf-8", errors="replace"
                            )
                        )
                    header = " ".join(header_chunks)
                    if _DEVICE_FUNC_ATTR_RE.search(header):
                        start_l = int(node.start_point.row) + 1
                        end_l = int(node.end_point.row) + 1
                        device_lines.update(range(start_l, end_l + 1))
                for child in node.children:
                    _visit_fn(child)

            _visit_fn(tree.root_node)
        except (UnicodeDecodeError, RuntimeError, TypeError, ValueError):
            pass

    # Pass 2: lightweight brace-depth fallback on comment/string-stripped source
    lines = code_only.split("\n")
    in_device_fn = False
    device_brace_depth = 0
    pending_device_header = False

    for lineno, line in enumerate(lines, start=1):
        if not in_device_fn:
            if _DEVICE_FUNC_ATTR_RE.search(line):
                pending_device_header = True
            if pending_device_header:
                if ";" in line and "{" not in line:
                    # Forward declaration only
                    pending_device_header = False
                    continue
                if "{" in line:
                    in_device_fn = True
                    pending_device_header = False
                    device_lines.add(lineno)
                    device_brace_depth = line.count("{") - line.count("}")
                    if device_brace_depth <= 0:
                        in_device_fn = False
                        device_brace_depth = 0
                    continue
        else:
            device_lines.add(lineno)
            device_brace_depth += line.count("{") - line.count("}")
            if device_brace_depth <= 0:
                in_device_fn = False
                device_brace_depth = 0

    return device_lines


# ============================================================
# Compiled rule regex patterns
# ============================================================

_WARP_SYNC_FN = (
    r"(?:__shfl_(?:up_|down_|xor_)?sync|__ballot_sync|__any_sync|__all_sync|__match_(?:any|all)_sync)"
)
_MASK_32_EXPR = (
    r"(?:0[xX][fF]{8}(?:[uU](?:[lL]{0,2})?)?\b|~\s*0[uU]\b|\bUINT_MAX\b|\bUINT32_MAX\b)"
)
_EXPR_LHS = r"(?:\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*|\))"
_TYPE_32BIT = (
    r"(?:(?:std::)?u?int32_t|unsigned\s+int|unsigned(?!\s+(?:long|short|char|int128|__int128)))"
)

# (pattern, message, suggestion, requires_device_or_gpu_ident)
_W64_001_PATTERNS: tuple[tuple[re.Pattern[str], str, str, bool], ...] = (
    (
        re.compile(
            r"#\s*define\s+\w*(?:WARP_?SIZE|WARP_?SZ|WARP_?WIDTH|SUBGROUP_?SIZE)\w*\s+32\b",
            re.IGNORECASE,
        ),
        "Hardcoded warp size macro set to 32.",
        "Replace `#define WARP_SIZE 32` with runtime `warpSize` (64 on CDNA Wave64, 32 on RDNA/CUDA).",
        False,
    ),
    (
        re.compile(
            r"#\s*define\s+\w*WARP_?MASK\w*\s+(?:31|0x1[fF])\b",
            re.IGNORECASE,
        ),
        "Hardcoded Wave32 warp lane mask (31 / 0x1F).",
        "Compute the lane mask dynamically via `(warpSize - 1)` instead of `31`.",
        False,
    ),
    (
        re.compile(
            r"\b(?:(?:constexpr|const|static)\s+)*(?:int|unsigned(?:\s+int)?|size_t|uint32_t|auto)\s+"
            r"(?:k?[Ww]arp_?[Ss]ize|WARP_?SIZE)\s*=\s*32\b"
        ),
        "Hardcoded warp size constant initialized to 32.",
        "Use `warpSize` instead of a compile-time constant `32`.",
        False,
    ),
    (
        re.compile(rf"{_EXPR_LHS}\s*&\s*(?P<op>31|0x1[fF])\b"),
        "Bitwise lane extraction `& 31` assumes 32-thread warps.",
        "Use `tid & (warpSize - 1)` or `tid % warpSize` so all 64 lanes are indexed on Wave64.",
        True,
    ),
    (
        re.compile(rf"{_EXPR_LHS}\s*%\s*(?P<op>32)\b"),
        "Modulo `% 32` assumes 32-thread warps.",
        "Replace `% 32` with `% warpSize`.",
        True,
    ),
    (
        re.compile(rf"{_EXPR_LHS}\s*>>\s*(?P<op>5)\b"),
        "Bitshift `>> 5` divides by 32 and assumes Wave32 warp IDs.",
        "Replace `>> 5` with `/ warpSize` (or `(warpSize == 64 ? 6 : 5)`).",
        True,
    ),
    (
        re.compile(
            r"\b(?:shared\w*|sdata\w*|smem\w*)\s*\[[^\]]*(?P<op>/\s*32)\b",
        ),
        "Shared-memory warp indexing divides by hardcoded `32`.",
        "Index shared memory by `tid / warpSize` and size buffers with `blockDim.x / warpSize`.",
        True,
    ),
    (
        re.compile(
            r"\b(?:tid|tidx|threadIdx\.x|lane|lane_?id|laneId|warp|warp_?id|warpId|wid|"
            r"blockDim\.x|BLOCK_SIZE|THREADS|num_?warps|nwarps)\b[^;\n]*(?P<op>/\s*32)\b"
        ),
        "Warp/thread math divides by hardcoded `32`.",
        "Replace `/ 32` with `/ warpSize`.",
        True,
    ),
    (
        re.compile(
            r"(?:\b(?:warp\w*|wid|lane\w*)\s*=\s*[^;\n]*(?:\*\s*32|<<\s*5)"
            r"|\b(?:warp\w*|wid)\s*\*\s*32\b|\b32\s*\*\s*(?:warp\w*|wid))\b"
        ),
        "Warp offset math multiplies by 32 / shifts by 5.",
        "Multiply by `warpSize` instead of hardcoded `32` or `<< 5`.",
        True,
    ),
    (
        re.compile(
            r"\b__shared__\s+[\w:<>]+\s+\w*(?:warp|reduce|sum|sdata|shared)\w*\s*\[\s*32\s*\](?!\s*\[)"
        ),
        "1D per-warp shared-memory array sized to 32 assumes Wave32 or <=32 warps.",
        "Size shared arrays dynamically or for Wave64 (`64` / `blockDim.x / warpSize`).",
        False,
    ),
)

_W64_002_CALL_RE = re.compile(
    rf"\b{_WARP_SYNC_FN}\s*\(\s*(?:\([^)]+\)\s*)?(?P<mask>{_MASK_32_EXPR})"
)
_W64_002_ACTIVEMASK_RE = re.compile(
    rf"(?:__activemask\s*\(\s*\)[^;\n]*(?P<mask1>{_MASK_32_EXPR})"
    rf"|(?P<mask2>{_MASK_32_EXPR})[^;\n]*__activemask\s*\(\s*\))"
)

_W64_003_DECL_RE = re.compile(
    rf"\b(?P<decl>{_TYPE_32BIT})\s+[A-Za-z_]\w*\s*=\s*"
    rf"(?:__ballot(?:_sync)?|__activemask)\s*\("
)
_W64_003_CAST_RE = re.compile(
    rf"(?:\(\s*{_TYPE_32BIT}\s*\)|static_cast\s*<\s*{_TYPE_32BIT}\s*>\s*\()\s*"
    rf"(?:__ballot(?:_sync)?|__activemask)\s*\("
)

_W64_004_LOOP_RE = re.compile(
    r"\bfor\s*\(\s*(?:(?:int|unsigned(?:\s+int)?|uint32_t|size_t)\s+)?(?P<var>[A-Za-z_]\w*)\s*=\s*16\b"
    r"[^;]*;[^;]*;\s*[^)]*(?:/=\s*2|>>=\s*1|=\s*(?P=var)\s*/\s*2|=\s*(?P=var)\s*>>\s*1)"
)
_SHFL_CALL_RE = re.compile(r"\b__shfl(?:_(?:up|down|xor))?(?:_sync)?\s*\(")
_UNROLLED_SHFL_16_RE = re.compile(
    r"\b__shfl_(?:down|xor)(?:_sync)?\s*\([^;\n]*,\s*16\s*(?:,|\))"
)
_UNROLLED_SHFL_32_RE = re.compile(
    r"\b__shfl_(?:down|xor)(?:_sync)?\s*\([^;\n]*,\s*32\s*(?:,|\))"
)

# CF-W64-005: 32-bit bit-intrinsics on ballot/activemask values
_INTRINSIC_32_RE = re.compile(
    r"\b(?P<fn>__(?:popc|ffs|clz|brev))\s*\(\s*(?P<arg>[^()\n;]+)\s*\)"
)
_INTRINSIC_32_NESTED_RE = re.compile(
    r"\b(?P<fn>__(?:popc|ffs|clz|brev))\s*\(\s*(?:__ballot(?:_sync)?|__activemask)\s*\("
)
_BALLOT_VAR_ASSIGN_RE = re.compile(
    r"\b(?P<var>[A-Za-z_]\w*)\s*=\s*(?:\([^)]+\)\s*)?(?:__ballot(?:_sync)?|__activemask)\s*\("
)

# CF-W64-006: 32-bit lane bit-shift
_LANE_SHIFT_RE = re.compile(
    r"\b(?P<lit>1[uU]?|0x0*1[uU]?)\b\s*<<\s*(?P<rhs>\([^)\n]+\)|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)"
)
_LANE_SHIFT_RHS_RE = re.compile(
    r"\b(?:lane\w*|threadIdx(?:\.[xyz])?|tid\w*|src_?lane|warp_?lane)\b",
    re.IGNORECASE,
)
_WIDE_SHIFT_CAST_RE = re.compile(
    r"(?:(?:std::)?u?int64_t|unsigned\s+long\s+long|size_t|uintptr_t|[A-Za-z_]\w*mask\w*_t)"
    r"\s*(?:\)\s*|>\s*\(\s*)?$"
)

# CF-W64-007: __syncwarp(partial_mask)
_SYNCWARP_RE = re.compile(r"\b__syncwarp\s*\(")
_FULL_SYNCWARP_MASKS = frozenset({
    "0xffffffff",
    "0xffffffffu",
    "0xfffffffful",
    "0xffffffffull",
    "0xffffffffffffffff",
    "0xffffffffffffffffu",
    "0xffffffffffffffffull",
    "~0",
    "~0u",
    "~0ul",
    "~0ull",
    "-1",
    "uint_max",
    "uint32_max",
})

# CF-CDNA-001: Hardware texture/surface APIs unsupported on CDNA
_CDNA_TEXTURE_RE = re.compile(
    r"\b(?:tex(?:1D|2D|3D|1Dfetch|1DLod|2DLod|2Dgather|1DLayered|2DLayered|Cubemap)(?:Layered)?"
    r"|surf(?:1D|2D|3D)(?:read|write)"
    r"|(?:cuda|hip)(?:TextureObject_t|SurfaceObject_t|CreateTextureObject|DestroyTextureObject"
    r"|CreateSurfaceObject|DestroySurfaceObject))\b"
)

# CF-ARCH-001: NVIDIA-only async copy / TMA / Hopper primitives
_ARCH_ASYNC_TMA_RE = re.compile(
    r"\b(?:__pipeline_memcpy_async|__pipeline_commit|__pipeline_wait_prior"
    r"|cuda::memcpy_async|cuda::pipeline|cp\.async(?:\.bulk)?"
    r"|CUtensorMap|cuTensorMapEncode(?:Tiled|Im2col))\b"
)

# CF-FP8-001: CUDA FP8 headers / types
_FP8_INCLUDE_RE = re.compile(
    r"#\s*include\s*[<\"](?:[^>\"]*/)?cuda_fp8\.h(?:pp)?[>\"]"
)
_FP8_SYM_RE = re.compile(
    r"\b(?:__nv_fp8(?:x[24])?_(?:e4m3|e5m2)|__nv_fp8_storage_t|__nv_cvt_float_to_fp8)\b"
)

# CF-ROCM-001: Deprecated ROCm 7.x wavefront macro
_ROCM_WAVEFRONT_MACRO_RE = re.compile(r"\b__AMDGCN_WAVEFRONT_SIZE(?:__)?\b")

_LAUNCH_BOUNDS_RE = re.compile(r"\b__launch_bounds__\s*\(")
_ASM_RE = re.compile(
    r"\b(?:__asm__|__asm|asm)\s*(?:(?:__volatile__|volatile|inline|goto)\s*)*\("
)
_AMDGPU_ASM_OPCODE_RE = re.compile(
    r"\b(?:(?:v|s|ds|flat|global|buffer|tbuffer|image|exp)_[a-z0-9_]+"
    r"|s_(?:waitcnt|nop|barrier|sendmsg|wakeup|sleep))\b"
)
_AMDGPU_ASM_CONSTRAINT_RE = re.compile(r'"[+=&%]*[va]"')
_PTX_OPCODE_RE = re.compile(
    r"\b(?:mov|ld|st|add|sub|mul|fma|mad|bar|membar|prefetch|cp\.async|"
    r"w?mma|wgmma|red|atom|shfl|vote|activemask)\.[a-z0-9_]+\b|"
    r"\.(?:reg|param|shared|global|local)\b"
)


def _is_amdgpu_inline_asm(asm_text: str) -> bool:
    """Return True if an inline assembly block clearly targets AMDGPU ISA rather than PTX."""
    if _PTX_OPCODE_RE.search(asm_text):
        return False
    return bool(
        _AMDGPU_ASM_OPCODE_RE.search(asm_text)
        or _AMDGPU_ASM_CONSTRAINT_RE.search(asm_text)
    )

_WMMA_INCLUDE_RE = re.compile(r'#\s*include\s*[<"](?:(?:nv)?cuda/)?mma\.h[>"]')
_WMMA_NS_RE = re.compile(r"\bnvcuda\s*::\s*wmma\b|(?<!roc)\bwmma\s*::")
_WMMA_PTX_RE = re.compile(r"\b(?:w?mma\.sync|wgmma\.mma_async)\b")

_CG_SUBWARP_RE = re.compile(
    r"\b(?:(?:cooperative_groups|cg)\s*::\s*)?tiled_partition\s*<\s*(?:32|16|8|4|2)\s*>"
)

_LIB_RULES: tuple[tuple[str, Severity, re.Pattern[str], str, str], ...] = (
    (
        "cudnn",
        "warning",
        re.compile(r"#\s*include\s*[<\"][^>\"]*cudnn[^>\"]*[>\"]|\bcudnn[A-Z]\w*|\bCUDNN_\w+"),
        "cuDNN API/header detected; requires semantic migration to AMD MIOpen.",
        "Replace cuDNN descriptors and calls with MIOpen (`<miopen/miopen.h>`, `miopenHandle_t`, `miopenConvolutionForward`).",
    ),
    (
        "cublaslt",
        "warning",
        re.compile(r"#\s*include\s*[<\"][^>\"]*cublasLt[^>\"]*[>\"]|\bcublasLt[A-Z]\w*|\bCUBLASLT_\w+"),
        "cuBLASLt API detected; requires migration to hipBLASLt.",
        "Replace `cublasLt*` symbols with `hipblasLt*` (`<hipblaslt/hipblaslt.h>`).",
    ),
    (
        "tf32",
        "warning",
        re.compile(r"\b(?:CUBLAS_TF32_TENSOR_OP_MATH|CUBLAS_COMPUTE_32F_FAST_TF32|TF32)\b"),
        "NVIDIA TF32 precision mode detected; AMD CDNA GPUs have no hardware TF32.",
        "Use `HIPBLAS_COMPUTE_32F` (FP32) or `FP16`/`BF16` MFMA matrix paths instead of TF32.",
    ),
    (
        "cufft",
        "info",
        re.compile(r"#\s*include\s*[<\"][^>\"]*cufft[^>\"]*[>\"]|\bcufft[A-Z]\w*|\bCUFFT_\w+"),
        "cuFFT API detected; migrate to hipFFT / rocFFT.",
        "Replace `<cufft.h>` and `cufft*` calls with `<hipfft/hipfft.h>` and `hipfft*`.",
    ),
    (
        "curand",
        "info",
        re.compile(r"#\s*include\s*[<\"][^>\"]*curand[^>\"]*[>\"]|\bcurand(?:_kernel)?[A-Z_]?\w*|\bCURAND_\w+"),
        "cuRAND API detected; migrate to hipRAND / rocRAND.",
        "Replace `curand*` headers and APIs with `<hiprand/hiprand.h>` / `<hiprand/hiprand_kernel.h>` and `hiprand*`.",
    ),
    (
        "nccl",
        "info",
        re.compile(r"#\s*include\s*[<\"][^>\"]*nccl[^>\"]*[>\"]|\bnccl[A-Z]\w*|\bNCCL_\w+"),
        "NCCL collective communication API detected; migrate to AMD RCCL.",
        "Link against `rccl` (`<rccl/rccl.h>`); HIP/RCCL retains compatible `nccl*` symbols.",
    ),
    (
        "cudaResourceDesc",
        "warning",
        re.compile(r"\bcudaResourceDesc\b"),
        "CUDA runtime texture descriptor `cudaResourceDesc` requires HIP runtime mapping.",
        "Use HIP runtime `hipResourceDesc` (not driver-API `HIP_RESOURCE_DESC`).",
    ),
)

_NVCC_FLAG_RULES: tuple[tuple[str, re.Pattern[str], str, str], ...] = (
    (
        "nvcc:--maxregcount",
        re.compile(r"(?:--maxregcount|-maxrregcount)(?:=\d+|\s+\d+)?\b"),
        "Unsupported nvcc flag `--maxregcount` / `-maxrregcount`.",
        "Remove nvcc register cap or use `-mllvm -amdgpu-vgpr-count=...` / `__launch_bounds__` for hipcc.",
    ),
    (
        "nvcc:-gencode",
        re.compile(r"(?:-gencode|--generate-code)(?:=|\s+)[^\s;\"']+"),
        "Unsupported nvcc flag `-gencode`.",
        "Replace `-gencode` with `--offload-arch=gfx942` (or target AMDGPU ISA) for hipcc.",
    ),
    (
        "nvcc:--use_fast_math",
        re.compile(r"(?:--use_fast_math|-use_fast_math)\b"),
        "Unsupported nvcc flag `--use_fast_math`.",
        "Replace `--use_fast_math` with `-ffast-math` for hipcc/clang.",
    ),
    (
        "nvcc:-Xptxas",
        re.compile(r"-Xptxas(?:=|\s+)[^\s;\"']+"),
        "Unsupported nvcc flag `-Xptxas` targets NVIDIA PTX assembler.",
        "Remove `-Xptxas` options or pass AMDGPU LLVM options via `-mllvm` for hipcc.",
    ),
)


def _split_top_level_args(text: str, open_paren_idx: int) -> list[str] | None:
    """Split comma-separated arguments starting at `open_paren_idx`."""
    if open_paren_idx >= len(text) or text[open_paren_idx] != "(":
        return None
    depth = 0
    current: list[str] = []
    args: list[str] = []
    i = open_paren_idx
    while i < len(text):
        ch = text[i]
        if ch == "(":
            if depth > 0:
                current.append(ch)
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                arg = "".join(current).strip()
                if arg or args:
                    args.append(arg)
                return args
            current.append(ch)
        elif ch == "," and depth == 1:
            args.append("".join(current).strip())
            current = []
        elif depth >= 1:
            current.append(ch)
        i += 1
    return None


def _is_build_file(filename: str) -> bool:
    p = Path(filename)
    return p.name in _BUILD_FILENAMES or p.suffix.lower() in _BUILD_SUFFIXES


def _normalize_target(target: str | None) -> TargetArch:
    norm = (target or "all").strip().lower()
    if norm not in _VALID_TARGETS:
        raise ValueError(f"Invalid target architecture {target!r}; expected cdna, rdna, or all")
    return norm  # type: ignore[return-value]


def _is_suppressed(
    rule_id: str,
    line: int,
    suppressed_lines: dict[int, set[str] | None],
    ignore_rules: frozenset[str],
    cuda_only_lines: set[int],
) -> bool:
    if rule_id in ignore_rules:
        return True
    if line in cuda_only_lines:
        return True
    if line in suppressed_lines:
        line_rules = suppressed_lines[line]
        if line_rules is None or rule_id in line_rules:
            return True
    return False


def _add_finding(
    findings: list[AuditFinding],
    seen: set[tuple[str, int, int]],
    line_index: _LineIndex,
    *,
    rule_id: str,
    severity: Severity,
    filename: str,
    line: int,
    column: int,
    message: str,
    suggestion: str,
    suppressed_lines: dict[int, set[str] | None] | None = None,
    ignore_rules: frozenset[str] = frozenset(),
    cuda_only_lines: set[int] | None = None,
) -> None:
    if _is_suppressed(
        rule_id,
        line,
        suppressed_lines or {},
        ignore_rules,
        cuda_only_lines or set(),
    ):
        return
    key = (rule_id, line, column)
    if key in seen:
        return
    seen.add(key)
    findings.append(
        AuditFinding(
            rule_id=rule_id,
            severity=severity,
            file=filename,
            line=line,
            column=column,
            snippet=line_index.snippet_at(line),
            message=message,
            suggestion=suggestion,
        )
    )


def _run_tree_sitter_audit(
    source: str,
    filename: str,
    line_index: _LineIndex,
    findings: list[AuditFinding],
    seen: set[tuple[str, int, int]],
    *,
    suppressed_lines: dict[int, set[str] | None],
    ignore_rules: frozenset[str],
    cuda_only_lines: set[int],
    parsed_tree: tuple[bytes, Any] | None = None,
) -> None:
    """Run AST-based checks via tree-sitter when available."""
    if parsed_tree is not None:
        source_bytes, tree = parsed_tree
    else:
        parser = _get_tree_sitter_parser()
        if parser is None:
            return
        try:
            source_bytes = source.encode("utf-8")
            tree = parser.parse(source_bytes)
        except (UnicodeDecodeError, RuntimeError, TypeError, ValueError):
            return

    def _text(node) -> str:
        return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def _is_32bit_decl(decl_node) -> bool:
        """Check whether a declaration node declares a 32-bit integer type."""
        type_parts: list[str] = []
        for child in decl_node.children:
            if child.type in ("init_declarator", "identifier", ";"):
                break
            if child.type != "comment":
                type_parts.append(_text(child))
        type_str = " ".join(type_parts)
        if any(w in type_str for w in ("long", "short", "char", "64")):
            return False
        return bool(re.search(rf"\b{_TYPE_32BIT}\b", type_str))

    def _extract_decl_var_names(decl_node) -> list[str]:
        names: list[str] = []
        for child in decl_node.children:
            if child.type == "identifier":
                names.append(_text(child))
            elif child.type == "init_declarator":
                for sub in child.children:
                    if sub.type == "identifier":
                        names.append(_text(sub))
                        break
        return names

    def _contains_shfl(node) -> bool:
        if node.type == "comment" or node.type in (
            "string_literal",
            "raw_string_literal",
            "char_literal",
        ):
            return False
        if node.type == "call_expression":
            for c in node.children:
                if c.type == "identifier" and _text(c).startswith("__shfl"):
                    return True
        return any(_contains_shfl(c) for c in node.children)

    def _for_starts_at_16_halving(for_node) -> bool:
        header_parts: list[str] = []
        for child in for_node.children:
            if (
                child.type in ("compound_statement", "expression_statement", "return_statement")
                and child.prev_sibling is not None
                and _text(child.prev_sibling) == ")"
            ):
                break
            header_parts.append(_text(child))
            if _text(child) == ")":
                break
        header = " ".join(header_parts)
        return bool(_W64_004_LOOP_RE.search(header))

    def _is_ballot_rhs(rhs_text: str) -> bool:
        cleaned = re.sub(r"^\s*(?:\([^)]+\)\s*)*", "", rhs_text.strip())
        return bool(re.match(r"^(?:__ballot(?:_sync)?|__activemask)\s*\(", cleaned))

    def _visit(node, vars_32bit: set[str], ballot_vars: set[str]) -> None:
        if node.type == "comment":
            return

        if node.type == "function_definition":
            local_32: set[str] = set()
            local_ballot: set[str] = set()
            for child in node.children:
                _visit(child, local_32, local_ballot)
            return

        if node.type == "compound_statement":
            scoped_32 = set(vars_32bit)
            scoped_ballot = set(ballot_vars)
            for child in node.children:
                _visit(child, scoped_32, scoped_ballot)
            return

        if node.type == "gnu_asm_expression":
            asm_txt = _text(node)
            if not _is_amdgpu_inline_asm(asm_txt):
                line, col = line_index.from_ts_point(node.start_point)
                _add_finding(
                    findings,
                    seen,
                    line_index,
                    rule_id="CF-PTX-001",
                    severity="error",
                    filename=filename,
                    line=line,
                    column=col,
                    message="Inline PTX assembly block (`asm` / `__asm__`) is not portable to AMDGPU.",
                    suggestion=_RULE_CATALOG["CF-PTX-001"]["help"],
                    suppressed_lines=suppressed_lines,
                    ignore_rules=ignore_rules,
                    cuda_only_lines=cuda_only_lines,
                )
            for child in node.children:
                if child.type == "string_literal":
                    txt = _text(child)
                    m = _WMMA_PTX_RE.search(txt)
                    if m:
                        s_line, s_col = line_index.from_ts_point(child.start_point)
                        _add_finding(
                            findings,
                            seen,
                            line_index,
                            rule_id="CF-WMMA-001",
                            severity="error",
                            filename=filename,
                            line=s_line,
                            column=s_col,
                            message=f"PTX Tensor Core instruction `{m.group(0)}` requires rocWMMA or MFMA.",
                            suggestion=_RULE_CATALOG["CF-WMMA-001"]["help"],
                            suppressed_lines=suppressed_lines,
                            ignore_rules=ignore_rules,
                            cuda_only_lines=cuda_only_lines,
                        )
            return

        if node.type == "declaration":
            declared = _extract_decl_var_names(node)
            is_32 = _is_32bit_decl(node)
            if is_32:
                vars_32bit.update(declared)
            else:
                vars_32bit.difference_update(declared)

            for child in node.children:
                if child.type == "init_declarator":
                    sub_ids = [c for c in child.children if c.type == "identifier"]
                    var_name = _text(sub_ids[0]) if sub_ids else ""
                    rhs_txt = _text(child)
                    eq_idx = rhs_txt.find("=")
                    rhs_only = rhs_txt[eq_idx + 1 :].strip() if eq_idx != -1 else ""
                    if rhs_only and _is_ballot_rhs(rhs_only):
                        if var_name:
                            ballot_vars.add(var_name)
                        if is_32:
                            line, col = line_index.from_ts_point(node.start_point)
                            _add_finding(
                                findings,
                                seen,
                                line_index,
                                rule_id="CF-W64-003",
                                severity="error",
                                filename=filename,
                                line=line,
                                column=col,
                                message=(
                                    "32-bit integer stores `__ballot` / `__ballot_sync` / "
                                    "`__activemask` result (truncates lanes 32-63 on Wave64)."
                                ),
                                suggestion=_RULE_CATALOG["CF-W64-003"]["help"],
                                suppressed_lines=suppressed_lines,
                                ignore_rules=ignore_rules,
                                cuda_only_lines=cuda_only_lines,
                            )
                    elif var_name in ballot_vars:
                        ballot_vars.discard(var_name)

        if node.type == "assignment_expression":
            children = [c for c in node.children if c.type != "comment"]
            if len(children) >= 3 and children[0].type == "identifier":
                lhs = _text(children[0])
                rhs = _text(children[-1])
                if _is_ballot_rhs(rhs):
                    ballot_vars.add(lhs)
                    if lhs in vars_32bit:
                        line, col = line_index.from_ts_point(node.start_point)
                        _add_finding(
                            findings,
                            seen,
                            line_index,
                            rule_id="CF-W64-003",
                            severity="error",
                            filename=filename,
                            line=line,
                            column=col,
                            message=(
                                f"32-bit variable `{lhs}` stores `__ballot` / `__ballot_sync` / "
                                "`__activemask` result (truncates lanes 32-63 on Wave64)."
                            ),
                            suggestion=_RULE_CATALOG["CF-W64-003"]["help"],
                            suppressed_lines=suppressed_lines,
                            ignore_rules=ignore_rules,
                            cuda_only_lines=cuda_only_lines,
                        )
                else:
                    ballot_vars.discard(lhs)

        if node.type == "for_statement" and _for_starts_at_16_halving(node) and _contains_shfl(node):
            line, col = line_index.from_ts_point(node.start_point)
            _add_finding(
                findings,
                seen,
                line_index,
                rule_id="CF-W64-004",
                severity="error",
                filename=filename,
                line=line,
                column=col,
                message="Warp-shuffle reduction loop starts at `offset = 16` (misses stride 32 on Wave64).",
                suggestion=_RULE_CATALOG["CF-W64-004"]["help"],
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )

        if node.type == "call_expression":
            fn_name = ""
            arg_list_node = None
            for child in node.children:
                if child.type == "identifier" and not fn_name:
                    fn_name = _text(child)
                elif child.type == "argument_list":
                    arg_list_node = child

            if fn_name == "__launch_bounds__" and arg_list_node is not None:
                args = [
                    c for c in arg_list_node.children
                    if c.type not in ("(", ")", ",", "comment")
                ]
                if len(args) >= 2:
                    line, col = line_index.from_ts_point(node.start_point)
                    _add_finding(
                        findings,
                        seen,
                        line_index,
                        rule_id="CF-ATTR-001",
                        severity="warning",
                        filename=filename,
                        line=line,
                        column=col,
                        message=(
                            "`__launch_bounds__(maxThreads, minBlocks)` 2nd argument means "
                            "minWavesPerEU on AMD HIP (not minBlocksPerSM)."
                        ),
                        suggestion=_RULE_CATALOG["CF-ATTR-001"]["help"],
                        suppressed_lines=suppressed_lines,
                        ignore_rules=ignore_rules,
                        cuda_only_lines=cuda_only_lines,
                    )
            elif arg_list_node is not None and re.fullmatch(_WARP_SYNC_FN, fn_name):
                args = [
                    c for c in arg_list_node.children
                    if c.type not in ("(", ")", ",", "comment")
                ]
                if args:
                    first_arg = args[0]
                    first_txt = _text(first_arg).strip()
                    if re.fullmatch(_MASK_32_EXPR, first_txt):
                        line, col = line_index.from_ts_point(first_arg.start_point)
                        _add_finding(
                            findings,
                            seen,
                            line_index,
                            rule_id="CF-W64-002",
                            severity="error",
                            filename=filename,
                            line=line,
                            column=col,
                            message=(
                                f"32-bit active mask `{first_txt}` in `{fn_name}` "
                                "excludes lanes 32-63 on Wave64."
                            ),
                            suggestion=_RULE_CATALOG["CF-W64-002"]["help"],
                            suppressed_lines=suppressed_lines,
                            ignore_rules=ignore_rules,
                            cuda_only_lines=cuda_only_lines,
                        )
            elif fn_name in ("__popc", "__ffs", "__clz", "__brev") and arg_list_node is not None:
                args = [
                    c for c in arg_list_node.children
                    if c.type not in ("(", ")", ",", "comment")
                ]
                if args:
                    arg_txt = _text(args[0]).strip()
                    if (
                        arg_txt in ballot_vars
                        or re.search(r"\b(?:__ballot(?:_sync)?|__activemask)\s*\(", arg_txt)
                    ):
                        line, col = line_index.from_ts_point(node.start_point)
                        _add_finding(
                            findings,
                            seen,
                            line_index,
                            rule_id="CF-W64-005",
                            severity="error",
                            filename=filename,
                            line=line,
                            column=col,
                            message=(
                                f"32-bit intrinsic `{fn_name}` applied to 64-bit warp ballot/activemask "
                                "truncates lanes 32-63 on Wave64."
                            ),
                            suggestion=_RULE_CATALOG["CF-W64-005"]["help"],
                            suppressed_lines=suppressed_lines,
                            ignore_rules=ignore_rules,
                            cuda_only_lines=cuda_only_lines,
                        )

        for child in node.children:
            _visit(child, vars_32bit, ballot_vars)

    _visit(tree.root_node, set(), set())


def _run_regex_audit(
    source: str,
    filename: str,
    line_index: _LineIndex,
    findings: list[AuditFinding],
    seen: set[tuple[str, int, int]],
    *,
    target: TargetArch,
    suppressed_lines: dict[int, set[str] | None],
    ignore_rules: frozenset[str],
    cuda_only_lines: set[int],
    parsed_tree: tuple[bytes, Any] | None = None,
) -> None:
    """Run deterministic regex checks on comment/string-masked source."""
    if _is_build_file(filename):
        build_clean = _mask_hash_comments(source)
        for _tag, pattern, msg, suggestion in _NVCC_FLAG_RULES:
            m = pattern.search(build_clean)
            if m:
                line, col = line_index.from_char_offset(m.start())
                _add_finding(
                    findings,
                    seen,
                    line_index,
                    rule_id="CF-LIB-001",
                    severity="warning",
                    filename=filename,
                    line=line,
                    column=col,
                    message=msg,
                    suggestion=suggestion,
                    suppressed_lines=suppressed_lines,
                    ignore_rules=ignore_rules,
                    cuda_only_lines=cuda_only_lines,
                )
        for _tag, sev, pattern, msg, suggestion in _LIB_RULES:
            m = pattern.search(build_clean)
            if m:
                line, col = line_index.from_char_offset(m.start())
                _add_finding(
                    findings,
                    seen,
                    line_index,
                    rule_id="CF-LIB-001",
                    severity=sev,
                    filename=filename,
                    line=line,
                    column=col,
                    message=msg,
                    suggestion=suggestion,
                    suppressed_lines=suppressed_lines,
                    ignore_rules=ignore_rules,
                    cuda_only_lines=cuda_only_lines,
                )
        return

    code_only = _strip_cpp_comments_and_strings(source)
    comments_masked = _mask_cpp_comments_only(source)
    device_lines = _find_device_scope_lines(source, code_only, parsed_tree=parsed_tree)
    code_lines = code_only.split("\n")

    # CF-W64-001: Hardcoded warp size 32 / lane math (bit-math requires GPU warp/thread idents)
    for pattern, msg, suggestion, needs_device in _W64_001_PATTERNS:
        for m in pattern.finditer(code_only):
            offset = m.start("op") if "op" in m.groupdict() else m.start()
            line, col = line_index.from_char_offset(offset)
            if needs_device:
                line_txt = code_lines[line - 1] if 0 <= line - 1 < len(code_lines) else ""
                if _WARP_SIZE_GUARD_RE.search(line_txt):
                    continue
                if "shared" in msg.lower():
                    if line not in device_lines and not _GPU_IDENT_RE.search(line_txt):
                        continue
                elif not _GPU_IDENT_RE.search(line_txt):
                    continue
            _add_finding(
                findings,
                seen,
                line_index,
                rule_id="CF-W64-001",
                severity="error",
                filename=filename,
                line=line,
                column=col,
                message=msg,
                suggestion=suggestion,
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )

    # CF-W64-002: 32-bit mask (0xffffffff, ~0u, UINT_MAX) in warp sync primitives
    for m in _W64_002_CALL_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start("mask"))
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-W64-002",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message=f"32-bit active mask `{m.group('mask').strip()}` in warp primitive excludes lanes 32-63 on Wave64.",
            suggestion=_RULE_CATALOG["CF-W64-002"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )
    for m in _W64_002_ACTIVEMASK_RE.finditer(code_only):
        grp = "mask1" if m.group("mask1") else "mask2"
        line, col = line_index.from_char_offset(m.start(grp))
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-W64-002",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message=f"32-bit mask `{m.group(grp).strip()}` applied to `__activemask()` truncates Wave64 lanes.",
            suggestion=_RULE_CATALOG["CF-W64-002"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )

    # CF-W64-003: 32-bit declaration / cast storing __ballot / __ballot_sync / __activemask
    for m in _W64_003_DECL_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
        if any(f.rule_id == "CF-W64-003" and f.line == line for f in findings):
            continue
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-W64-003",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message=(
                f"32-bit type `{m.group('decl')}` stores `__ballot` / `__ballot_sync` / "
                "`__activemask` result (truncates lanes 32-63 on Wave64)."
            ),
            suggestion=_RULE_CATALOG["CF-W64-003"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )
    for m in _W64_003_CAST_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
        if any(f.rule_id == "CF-W64-003" and f.line == line for f in findings):
            continue
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-W64-003",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message=(
                "32-bit cast on `__ballot` / `__ballot_sync` / `__activemask` truncates "
                "lanes 32-63 on Wave64."
            ),
            suggestion=_RULE_CATALOG["CF-W64-003"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )

    # CF-W64-004: Reduction loop starting at offset = 16
    for m in _W64_004_LOOP_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
        if any(f.rule_id == "CF-W64-004" and f.line == line for f in findings):
            continue
        tail = code_only[m.end() :]
        body_snippet = tail[:300]
        brace_idx = tail.find("{")
        semi_idx = tail.find(";")
        if brace_idx != -1 and (semi_idx == -1 or brace_idx < semi_idx):
            depth = 0
            for idx, ch in enumerate(tail[brace_idx:], start=brace_idx):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        body_snippet = tail[brace_idx : idx + 1]
                        break
        elif semi_idx != -1:
            body_snippet = tail[: semi_idx + 1]
        if _SHFL_CALL_RE.search(body_snippet):
            _add_finding(
                findings,
                seen,
                line_index,
                rule_id="CF-W64-004",
                severity="error",
                filename=filename,
                line=line,
                column=col,
                message="Warp-shuffle reduction loop starts at `offset = 16` (misses stride 32 on Wave64).",
                suggestion=_RULE_CATALOG["CF-W64-004"]["help"],
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )

    unrolled_16 = _UNROLLED_SHFL_16_RE.search(code_only)
    if unrolled_16 is not None and not _UNROLLED_SHFL_32_RE.search(code_only):
        line, col = line_index.from_char_offset(unrolled_16.start())
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-W64-004",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message="Unrolled warp-shuffle reduction starts at offset 16 without stride 32 for Wave64.",
            suggestion=_RULE_CATALOG["CF-W64-004"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )

    # CF-W64-005: 32-bit bit-intrinsics on ballot/activemask values (regex fallback)
    for m in _INTRINSIC_32_NESTED_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
        if any(f.rule_id == "CF-W64-005" and f.line == line for f in findings):
            continue
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-W64-005",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message=(
                f"32-bit intrinsic `{m.group('fn')}` applied to 64-bit warp ballot/activemask "
                "truncates lanes 32-63 on Wave64."
            ),
            suggestion=_RULE_CATALOG["CF-W64-005"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )
    ballot_vars_regex = {m.group("var") for m in _BALLOT_VAR_ASSIGN_RE.finditer(code_only)}
    if ballot_vars_regex:
        for m in _INTRINSIC_32_RE.finditer(code_only):
            arg_var = m.group("arg").strip()
            if arg_var in ballot_vars_regex:
                line, col = line_index.from_char_offset(m.start())
                if any(f.rule_id == "CF-W64-005" and f.line == line for f in findings):
                    continue
                _add_finding(
                    findings,
                    seen,
                    line_index,
                    rule_id="CF-W64-005",
                    severity="error",
                    filename=filename,
                    line=line,
                    column=col,
                    message=(
                        f"32-bit intrinsic `{m.group('fn')}` applied to ballot variable `{arg_var}` "
                        "truncates lanes 32-63 on Wave64."
                    ),
                    suggestion=_RULE_CATALOG["CF-W64-005"]["help"],
                    suppressed_lines=suppressed_lines,
                    ignore_rules=ignore_rules,
                    cuda_only_lines=cuda_only_lines,
                )

    # CF-W64-006: 32-bit lane bit-shift (1 << lane / 1u << lane)
    for m in _LANE_SHIFT_RE.finditer(code_only):
        rhs = m.group("rhs")
        if not _LANE_SHIFT_RHS_RE.search(rhs):
            continue
        prefix = code_only[max(0, m.start("lit") - 48) : m.start("lit")]
        if _WIDE_SHIFT_CAST_RE.search(prefix):
            continue
        line, col = line_index.from_char_offset(m.start("lit"))
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-W64-006",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message=(
                f"32-bit lane bit-shift `{m.group('lit')} << {rhs}` invokes undefined behavior "
                "when lane >= 32 on Wave64."
            ),
            suggestion=_RULE_CATALOG["CF-W64-006"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )

    # CF-W64-007: Partial __syncwarp(mask)
    for m in _SYNCWARP_RE.finditer(code_only):
        args = _split_top_level_args(code_only, m.end() - 1)
        if not args:
            continue
        raw_mask = args[0].strip()
        while raw_mask.startswith("(") and raw_mask.endswith(")"):
            raw_mask = raw_mask[1:-1].strip()
        norm_mask = re.sub(r"\s+", "", raw_mask).lower()
        if norm_mask and norm_mask not in _FULL_SYNCWARP_MASKS:
            line, col = line_index.from_char_offset(m.start())
            _add_finding(
                findings,
                seen,
                line_index,
                rule_id="CF-W64-007",
                severity="warning",
                filename=filename,
                line=line,
                column=col,
                message=(
                    f"Partial `__syncwarp({raw_mask})` mask has non-trivial divergence "
                    "semantics on AMD SIMT wavefronts."
                ),
                suggestion=_RULE_CATALOG["CF-W64-007"]["help"],
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )

    # CF-CDNA-001: Hardware texture/surface calls (error on cdna, warning on all, skipped on rdna)
    if target != "rdna":
        cdna_sev: Severity = "error" if target == "cdna" else "warning"
        for m in _CDNA_TEXTURE_RE.finditer(code_only):
            line, col = line_index.from_char_offset(m.start())
            _add_finding(
                findings,
                seen,
                line_index,
                rule_id="CF-CDNA-001",
                severity=cdna_sev,
                filename=filename,
                line=line,
                column=col,
                message=(
                    f"Hardware texture/image construct `{m.group(0)}` is unsupported on "
                    "AMD CDNA GPUs (`__HIP_NO_IMAGE_SUPPORT == 1`)."
                ),
                suggestion=_RULE_CATALOG["CF-CDNA-001"]["help"],
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )

    # Precompute inline asm(...) spans so PTX mnemonic tokens inside plain C++ strings are ignored
    asm_spans: list[tuple[int, int]] = []
    for _am in _ASM_RE.finditer(code_only):
        _open_idx = _am.end() - 1
        if _open_idx < len(code_only) and code_only[_open_idx] == "(":
            _depth = 0
            for _idx in range(_open_idx, len(code_only)):
                _ch = code_only[_idx]
                if _ch == "(":
                    _depth += 1
                elif _ch == ")":
                    _depth -= 1
                    if _depth == 0:
                        asm_spans.append((_am.start(), _idx + 1))
                        break

    def _in_asm_span(pos: int) -> bool:
        return any(start <= pos < end for start, end in asm_spans)

    # CF-ARCH-001: NVIDIA-only async copy / TMA / Hopper primitives
    for m in _ARCH_ASYNC_TMA_RE.finditer(comments_masked):
        matched = m.group(0)
        if (
            matched.startswith("cp.async")
            and code_only[m.start() : m.end()] != matched
            and not _in_asm_span(m.start())
        ):
            continue
        line, col = line_index.from_char_offset(m.start())
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-ARCH-001",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message=(
                f"NVIDIA-only async copy / Hopper TMA primitive `{m.group(0)}` "
                "has no direct AMD HIP equivalent."
            ),
            suggestion=_RULE_CATALOG["CF-ARCH-001"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )

    # CF-FP8-001: <cuda_fp8.h> / __nv_fp8_*
    for pat, scan_text in (
        (_FP8_INCLUDE_RE, comments_masked),
        (_FP8_SYM_RE, code_only),
    ):
        for m in pat.finditer(scan_text):
            line, col = line_index.from_char_offset(m.start())
            _add_finding(
                findings,
                seen,
                line_index,
                rule_id="CF-FP8-001",
                severity="warning",
                filename=filename,
                line=line,
                column=col,
                message=(
                    f"CUDA FP8 `{m.group(0).strip()}` differs from MI300X FNUZ FP8 "
                    "(E4M3FN vs E4M3FNUZ NaN/bias encoding)."
                ),
                suggestion=_RULE_CATALOG["CF-FP8-001"]["help"],
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )

    # CF-ROCM-001: Deprecated __AMDGCN_WAVEFRONT_SIZE macro (skip explicit ROCm < 7 guards)
    pre_rocm7_lines = _find_pre_rocm7_lines(source)
    for m in _ROCM_WAVEFRONT_MACRO_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
        if line in pre_rocm7_lines:
            continue
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-ROCM-001",
            severity="warning",
            filename=filename,
            line=line,
            column=col,
            message=(
                f"Deprecated ROCm macro `{m.group(0)}` detected (deprecated in ROCm 7.x / 10.x+)."
            ),
            suggestion=_RULE_CATALOG["CF-ROCM-001"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )

    # CF-ATTR-001: __launch_bounds__(maxThreads, minBlocks) 2+ args
    for m in _LAUNCH_BOUNDS_RE.finditer(code_only):
        args = _split_top_level_args(code_only, m.end() - 1)
        if args is not None and len(args) >= 2:
            line, col = line_index.from_char_offset(m.start())
            _add_finding(
                findings,
                seen,
                line_index,
                rule_id="CF-ATTR-001",
                severity="warning",
                filename=filename,
                line=line,
                column=col,
                message=(
                    "`__launch_bounds__(maxThreads, minBlocks)` 2nd argument means "
                    "minWavesPerEU on AMD HIP (not minBlocksPerSM)."
                ),
                suggestion=_RULE_CATALOG["CF-ATTR-001"]["help"],
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )

    # CF-PTX-001: Inline PTX (asm / asm volatile / __asm__)
    for m in _ASM_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
        if any(f.rule_id == "CF-PTX-001" and f.line == line for f in findings):
            continue
        asm_args = _split_top_level_args(comments_masked, m.end() - 1)
        asm_body = " ".join(asm_args) if asm_args else comments_masked[m.start() : m.start() + 240]
        if _is_amdgpu_inline_asm(asm_body):
            continue
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-PTX-001",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message="Inline PTX assembly block (`asm` / `__asm__`) is not portable to AMDGPU.",
            suggestion=_RULE_CATALOG["CF-PTX-001"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )

    # CF-WMMA-001: Tensor Core nvcuda::wmma / mma.h / mma.sync
    for m in _WMMA_INCLUDE_RE.finditer(comments_masked):
        line, col = line_index.from_char_offset(m.start())
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-WMMA-001",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message="CUDA Tensor Core header `<mma.h>` requires rocWMMA or MFMA on AMD GPUs.",
            suggestion=_RULE_CATALOG["CF-WMMA-001"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )
    for m in _WMMA_NS_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-WMMA-001",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message="NVIDIA Tensor Core `nvcuda::wmma` API requires rocWMMA or MFMA intrinsics.",
            suggestion=_RULE_CATALOG["CF-WMMA-001"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )
    for m in _WMMA_PTX_RE.finditer(comments_masked):
        matched = m.group(0)
        if code_only[m.start() : m.end()] != matched and not _in_asm_span(m.start()):
            continue
        line, col = line_index.from_char_offset(m.start())
        if any(f.rule_id == "CF-WMMA-001" and f.line == line for f in findings):
            continue
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-WMMA-001",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message=f"PTX Tensor Core instruction `{m.group(0)}` requires rocWMMA or MFMA.",
            suggestion=_RULE_CATALOG["CF-WMMA-001"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )

    # CF-CG-001: Sub-warp cooperative_groups::tiled_partition<32|16>
    for m in _CG_SUBWARP_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-CG-001",
            severity="warning",
            filename=filename,
            line=line,
            column=col,
            message=f"Sub-warp `{m.group(0)}` assumes Wave32/sub-warp tile sizing.",
            suggestion=_RULE_CATALOG["CF-CG-001"]["help"],
            suppressed_lines=suppressed_lines,
            ignore_rules=ignore_rules,
            cuda_only_lines=cuda_only_lines,
        )

    # CF-LIB-001: Library migration notes (first non-suppressed occurrence per category per file)
    hip_aliased_syms = {am.group(1) for am in _HIP_ALIAS_DEFINE_RE.finditer(comments_masked)}
    for _tag, sev, pattern, msg, suggestion in _LIB_RULES:
        for m in pattern.finditer(comments_masked):
            matched_tok = m.group(0)
            if (
                not matched_tok.lstrip().startswith("#")
                and code_only[m.start() : m.end()] != matched_tok
            ):
                continue
            line, col = line_index.from_char_offset(m.start())
            if (
                matched_tok.strip() in hip_aliased_syms
                or _HIP_ALIAS_DEFINE_RE.match(line_index.snippet_at(line))
            ):
                continue
            if _is_suppressed("CF-LIB-001", line, suppressed_lines, ignore_rules, cuda_only_lines):
                continue
            _add_finding(
                findings,
                seen,
                line_index,
                rule_id="CF-LIB-001",
                severity=sev,
                filename=filename,
                line=line,
                column=col,
                message=msg,
                suggestion=suggestion,
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )
            break

    # CF-LIB-001: Unsupported nvcc flags (e.g. inline CLI snippets)
    for _tag, pattern, msg, suggestion in _NVCC_FLAG_RULES:
        for m in pattern.finditer(code_only):
            line, col = line_index.from_char_offset(m.start())
            if _is_suppressed("CF-LIB-001", line, suppressed_lines, ignore_rules, cuda_only_lines):
                continue
            _add_finding(
                findings,
                seen,
                line_index,
                rule_id="CF-LIB-001",
                severity="warning",
                filename=filename,
                line=line,
                column=col,
                message=msg,
                suggestion=suggestion,
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )
            break


def load_audit_config(start_path: Path | str | None = None) -> AuditConfig:
    """Load optional ``[tool.crossfire]`` from ``pyproject.toml`` or ``crossfire.toml``."""
    base = Path(start_path).resolve() if start_path is not None else Path.cwd().resolve()
    if base.is_file():
        base = base.parent

    for directory in (base, *base.parents):
        cf_toml = directory / "crossfire.toml"
        if cf_toml.is_file():
            try:
                raw = tomllib.loads(cf_toml.read_text(encoding="utf-8"))
                section = raw.get("crossfire")
                if not isinstance(section, dict):
                    tool_tbl = raw.get("tool")
                    section = tool_tbl.get("crossfire") if isinstance(tool_tbl, dict) else raw
                if isinstance(section, dict):
                    return _parse_config_dict(section)
            except (OSError, tomllib.TOMLDecodeError, ValueError):
                return AuditConfig()

        pp_toml = directory / "pyproject.toml"
        if pp_toml.is_file():
            try:
                raw = tomllib.loads(pp_toml.read_text(encoding="utf-8"))
                tool_tbl = raw.get("tool")
                if isinstance(tool_tbl, dict) and isinstance(tool_tbl.get("crossfire"), dict):
                    return _parse_config_dict(tool_tbl["crossfire"])
            except (OSError, tomllib.TOMLDecodeError, ValueError):
                return AuditConfig()

    return AuditConfig()


def _parse_config_dict(section: dict) -> AuditConfig:
    target = _normalize_target(str(section.get("target", "all")))
    raw_ignore = section.get("ignore") or []
    raw_exclude = section.get("exclude") or []
    ignore = [str(r).strip().upper() for r in raw_ignore if str(r).strip()]
    exclude = [str(p).strip() for p in raw_exclude if str(p).strip()]
    return AuditConfig(target=target, ignore=ignore, exclude=exclude)


def _is_excluded(rel_posix: str, exclude_patterns: Sequence[str]) -> bool:
    for pat in exclude_patterns:
        norm = pat.strip().rstrip("/")
        if not norm:
            continue
        if (
            fnmatch.fnmatch(rel_posix, norm)
            or fnmatch.fnmatch(Path(rel_posix).name, norm)
            or rel_posix.startswith(f"{norm}/")
            or f"/{norm}/" in f"/{rel_posix}"
        ):
            return True
    return False


def audit_source(
    source: str,
    filename: str = "<input>",
    *,
    target: TargetArch | str = "all",
    ignore_rules: Sequence[str] | set[str] | frozenset[str] | None = None,
) -> list[AuditFinding]:
    """Audit a CUDA/HIP/build source string and return sorted deterministic findings."""
    if not source:
        return []

    norm_target = _normalize_target(target)
    norm_ignores = frozenset(r.strip().upper() for r in (ignore_rules or ()) if r.strip())
    effective_ignores = (
        norm_ignores | _W64_CDNA_ONLY_RULES if norm_target == "rdna" else norm_ignores
    )
    line_index = _LineIndex(source)
    suppressed_lines = _extract_suppressed_lines(source)
    cuda_only_lines = (
        _find_cuda_only_lines(source, target=norm_target)
        if not _is_build_file(filename)
        else set()
    )

    findings: list[AuditFinding] = []
    seen: set[tuple[str, int, int]] = set()

    parsed_tree: tuple[bytes, Any] | None = None
    if not _is_build_file(filename):
        parser = _get_tree_sitter_parser()
        if parser is not None:
            try:
                source_bytes = source.encode("utf-8")
                parsed_tree = (source_bytes, parser.parse(source_bytes))
            except (UnicodeDecodeError, RuntimeError, TypeError, ValueError):
                parsed_tree = None

        _run_tree_sitter_audit(
            source,
            filename,
            line_index,
            findings,
            seen,
            suppressed_lines=suppressed_lines,
            ignore_rules=effective_ignores,
            cuda_only_lines=cuda_only_lines,
            parsed_tree=parsed_tree,
        )

    _run_regex_audit(
        source,
        filename,
        line_index,
        findings,
        seen,
        target=norm_target,
        suppressed_lines=suppressed_lines,
        ignore_rules=effective_ignores,
        cuda_only_lines=cuda_only_lines,
        parsed_tree=parsed_tree,
    )

    if norm_target == "all":
        findings = [
            replace(f, message=f"{f.message} (CDNA Wave64)")
            if f.rule_id in _W64_CDNA_ONLY_RULES and "(CDNA Wave64)" not in f.message
            else f
            for f in findings
        ]

    findings.sort(key=lambda f: (f.file, f.line, f.column, f.rule_id))
    return findings


def audit_path(
    path: Path | str,
    *,
    target: TargetArch | str | None = None,
    ignore_rules: Sequence[str] | set[str] | frozenset[str] | None = None,
    exclude: Sequence[str] | None = None,
    max_workers: int | None = None,
) -> list[AuditFinding]:
    """Audit a single file or recursively scan a directory for CUDA/C++/build files."""
    target_path = Path(path)
    if not target_path.exists():
        raise FileNotFoundError(f"Audit path does not exist: {path}")

    cfg = load_audit_config(target_path)
    effective_target = _normalize_target(target if target is not None else cfg.target)
    merged_ignores = set(cfg.ignore)
    if ignore_rules:
        merged_ignores.update(r.strip().upper() for r in ignore_rules if r.strip())
    merged_excludes = list(cfg.exclude)
    if exclude:
        merged_excludes.extend(exclude)

    if target_path.is_file():
        text = target_path.read_text(encoding="utf-8", errors="replace")
        return audit_source(
            text,
            filename=target_path.as_posix(),
            target=effective_target,
            ignore_rules=merged_ignores,
        )

    root = target_path.resolve()
    files_to_scan: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(target_path, followlinks=False):
        safe_dirnames: list[str] = []
        for d in sorted(dirnames):
            dir_candidate = Path(dirpath) / d
            if dir_candidate.is_symlink():
                continue
            try:
                rel_dir = dir_candidate.resolve().relative_to(root).as_posix()
            except (OSError, ValueError):
                continue
            if not _is_excluded(rel_dir, merged_excludes):
                safe_dirnames.append(d)
        dirnames[:] = safe_dirnames
        for fname in sorted(filenames):
            candidate = Path(dirpath) / fname
            if candidate.is_symlink():
                try:
                    resolved = candidate.resolve(strict=True)
                except OSError:
                    continue
                if not resolved.is_relative_to(root):
                    continue
            rel_posix = candidate.resolve().relative_to(root).as_posix()
            if _is_excluded(rel_posix, merged_excludes):
                continue
            if fname in _TARGET_FILENAMES or candidate.suffix.lower() in (
                _TARGET_SUFFIXES | {".cmake", ".mk"}
            ):
                files_to_scan.append(candidate)

    sorted_files = sorted(files_to_scan, key=lambda p: p.as_posix())

    def _audit_one(file_path: Path) -> list[AuditFinding]:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        return audit_source(
            text,
            filename=file_path.as_posix(),
            target=effective_target,
            ignore_rules=merged_ignores,
        )

    all_findings: list[AuditFinding] = []
    workers = (
        max_workers
        if max_workers is not None
        else min(8, max(1, os.cpu_count() or 1))
    )
    if len(sorted_files) >= 8 and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for file_findings in executor.map(_audit_one, sorted_files):
                all_findings.extend(file_findings)
    else:
        for file_path in sorted_files:
            all_findings.extend(_audit_one(file_path))

    return all_findings


# ============================================================
# Baseline debt-gating
# ============================================================


def _normalize_relative_path(raw_path: str, base_dir: Path | None = None) -> str:
    """Normalize a finding file path into a stable POSIX relative path string."""
    if not raw_path or raw_path == "<input>":
        return "<input>"
    cleaned = raw_path.replace("\\", "/").strip().removeprefix("./")
    p = Path(cleaned)
    if p.is_absolute():
        base = (base_dir or Path.cwd()).resolve()
        try:
            rel = p.resolve().relative_to(base)
            return rel.as_posix()
        except ValueError:
            try:
                rel_unresolved = p.relative_to(base)
                return rel_unresolved.as_posix()
            except ValueError:
                return PurePosixPath(cleaned.lstrip("/")).as_posix()
    return PurePosixPath(cleaned).as_posix()


def finding_fingerprint(
    finding: AuditFinding | Mapping[str, Any],
    *,
    base_dir: Path | str | None = None,
) -> str:
    """Compute a line-number-independent fingerprint for baseline debt-gating.

    Uses the normalized relative path, ``rule_id``, and whitespace-normalized
    ``snippet`` so unrelated line-number shifts do not invalidate baselines.
    """
    if isinstance(finding, Mapping):
        raw_file = str(finding.get("file", "") or "")
        rule_id = str(finding.get("rule_id", "") or "").strip().upper()
        snippet = str(finding.get("snippet", "") or "")
    else:
        raw_file = finding.file
        rule_id = finding.rule_id.strip().upper()
        snippet = finding.snippet

    base = Path(base_dir) if base_dir is not None else None
    rel_path = _normalize_relative_path(raw_file, base_dir=base)
    norm_snippet = " ".join(snippet.split())
    payload = f"{rel_path}\0{rule_id}\0{norm_snippet}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def filter_against_baseline(
    findings: Sequence[AuditFinding],
    baseline_path: Path | str,
    *,
    base_dir: Path | str | None = None,
) -> list[AuditFinding]:
    """Filter findings against a prior ``crossfire audit --format json`` baseline.

    Matches by multiset count of ``finding_fingerprint(finding)`` so shifting lines
    in existing code stays suppressed while newly introduced findings (even on
    identical lines) are still reported.
    """
    raw = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("findings")
        if not isinstance(items, list):
            raise TypeError(
                f"Baseline JSON {baseline_path} must contain a 'findings' list."
            )
    elif isinstance(raw, list):
        items = raw
    else:
        raise TypeError(f"Unsupported baseline JSON structure in {baseline_path}.")

    base = Path(base_dir) if base_dir is not None else None
    baseline_counts: Counter[str] = Counter()
    for item in items:
        if isinstance(item, Mapping):
            baseline_counts[finding_fingerprint(item, base_dir=base)] += 1

    remaining: list[AuditFinding] = []
    for f in findings:
        fp = finding_fingerprint(f, base_dir=base)
        if baseline_counts[fp] > 0:
            baseline_counts[fp] -= 1
            continue
        remaining.append(f)
    return remaining


# ============================================================
# Output formatters
# ============================================================

def format_terminal(findings: list[AuditFinding]) -> str:
    """Format audit findings as a concise human-readable terminal report."""
    if not findings:
        return "No Wave64 or HIP migration issues found (0 findings)."

    lines: list[str] = []
    counts = {"error": 0, "warning": 0, "info": 0}
    for f in findings:
        counts[f.severity] = counts.get(f.severity, 0) + 1
        lines.append(
            f"{f.file}:{f.line}:{f.column}: {f.severity.upper()} [{f.rule_id}] {f.message}"
        )
        if f.snippet:
            lines.append(f"  | {f.snippet}")
        lines.append(f"  = suggestion: {f.suggestion}")

    lines.append(
        f"Summary: {len(findings)} finding(s) "
        f"({counts['error']} error(s), {counts['warning']} warning(s), {counts['info']} info)."
    )
    return "\n".join(lines)


def format_json(findings: list[AuditFinding]) -> str:
    """Format audit findings as structured JSON."""
    counts = {"error": 0, "warning": 0, "info": 0}
    for f in findings:
        counts[f.severity] = counts.get(f.severity, 0) + 1

    payload = {
        "findings": [asdict(f) for f in findings],
        "summary": {
            "total": len(findings),
            "errors": counts["error"],
            "warnings": counts["warning"],
            "info": counts["info"],
        },
    }
    return json.dumps(payload, indent=2)


def _sarif_level(severity: Severity) -> str:
    if severity == "info":
        return "note"
    return severity


def format_sarif(findings: list[AuditFinding]) -> str:
    """Format audit findings as SARIF 2.1.0 JSON for CI/GitHub Code Scanning."""
    rule_ids = list(_RULE_CATALOG.keys())
    rule_index = {rid: idx for idx, rid in enumerate(rule_ids)}

    rules = []
    for rid in rule_ids:
        meta = _RULE_CATALOG[rid]
        rules.append(
            {
                "id": rid,
                "name": meta["name"],
                "shortDescription": {"text": meta["short"]},
                "fullDescription": {"text": meta["full"]},
                "help": {"text": meta["help"]},
                "defaultConfiguration": {"level": meta["level"]},
            }
        )

    results = []
    for f in findings:
        uri = f.file.replace("\\", "/") if f.file != "<input>" else f.file
        result_obj: dict = {
            "ruleId": f.rule_id,
            "level": _sarif_level(f.severity),
            "message": {"text": f"{f.message} Suggestion: {f.suggestion}"},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": uri},
                        "region": {
                            "startLine": f.line,
                            "startColumn": f.column,
                            "snippet": {"text": f.snippet},
                        },
                    }
                }
            ],
            "properties": {"suggestion": f.suggestion},
        }
        if f.rule_id in rule_index:
            result_obj["ruleIndex"] = rule_index[f.rule_id]
        results.append(result_obj)

    try:
        from crossfire import __version__ as _driver_version
    except ImportError:
        _driver_version = "1.0.0"

    sarif = {
        "$schema": _SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Crossfire Wave64 Auditor",
                        "version": _driver_version,
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, indent=2)


def _escape_md_cell(text: str) -> str:
    """Escape HTML tags (<, >, &), pipes, backticks, and newlines for Markdown tables."""
    single_line = str(text).replace("\r", " ").replace("\n", " ").strip()
    return html.escape(single_line, quote=False).replace("|", "\\|").replace("`", "\\`")


def format_markdown(findings: list[AuditFinding]) -> str:
    """Format audit findings as GitHub-flavored Markdown with escaped C++/CUDA markup."""
    errors = sum(1 for f in findings if f.severity == "error")
    warnings = sum(1 for f in findings if f.severity == "warning")
    infos = sum(1 for f in findings if f.severity == "info")

    lines = [
        "# Crossfire Wave64 & ROCm Audit Report",
        "",
        f"**Total:** {len(findings)} | **Errors:** {errors} | **Warnings:** {warnings} | **Info:** {infos}",
        "",
    ]
    if not findings:
        lines.append("No Wave64 or ROCm portability hazards detected.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Severity | Rule | Location | Message | Snippet |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for f in findings:
        sev = _escape_md_cell(f.severity.upper())
        rule = _escape_md_cell(f.rule_id)
        loc = _escape_md_cell(f"{f.file}:{f.line}:{f.column}")
        msg = _escape_md_cell(f.message)
        snip = _escape_md_cell(f.snippet)
        lines.append(f"| `{sev}` | `{rule}` | `{loc}` | {msg} | <code>{snip}</code> |")
    return "\n".join(lines) + "\n"


def format_html(findings: list[AuditFinding]) -> str:
    """Format audit findings as a standalone HTML report with all fields HTML-escaped."""
    errors = sum(1 for f in findings if f.severity == "error")
    warnings = sum(1 for f in findings if f.severity == "warning")
    infos = sum(1 for f in findings if f.severity == "info")

    rows: list[str] = []
    for f in findings:
        sev_cls = html.escape(f.severity, quote=True)
        sev = html.escape(f.severity.upper(), quote=True)
        rule = html.escape(f.rule_id, quote=True)
        loc = html.escape(f"{f.file}:{f.line}:{f.column}", quote=True)
        msg = html.escape(f.message, quote=True)
        snip = html.escape(f.snippet, quote=True)
        sug = html.escape(f.suggestion, quote=True)
        rows.append(
            f'<tr class="sev-{sev_cls}">'
            f"<td><code>{sev}</code></td>"
            f"<td><code>{rule}</code></td>"
            f"<td><code>{loc}</code></td>"
            f"<td>{msg}<br><small>{sug}</small></td>"
            f"<td><pre><code>{snip}</code></pre></td>"
            f"</tr>"
        )

    body = (
        "<table><thead><tr>"
        "<th>Severity</th><th>Rule</th><th>Location</th><th>Message</th><th>Snippet</th>"
        "</tr></thead><tbody>" + "\n".join(rows) + "</tbody></table>"
        if rows
        else "<p>No Wave64 or ROCm portability hazards detected.</p>"
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        "<title>Crossfire Wave64 &amp; ROCm Audit Report</title></head><body>\n"
        "<h1>Crossfire Wave64 &amp; ROCm Audit Report</h1>\n"
        f"<p>Total: {len(findings)} | Errors: {errors} | Warnings: {warnings} | Info: {infos}</p>\n"
        f"{body}\n"
        "</body></html>\n"
    )
