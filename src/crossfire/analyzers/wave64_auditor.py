"""Wave64 & HIP migration static auditor for CUDA codebases and build files.

Deterministic AST (tree-sitter when available) + regex rule engine that flags
NVIDIA Wave32 assumptions, inline PTX, Tensor Core intrinsics, sub-warp
cooperative groups, `__launch_bounds__` semantic differences, CUDA-only
library calls, and unsupported `nvcc` build flags before or after translation.
"""
from __future__ import annotations

import json
import os
import re
from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from crossfire.analyzers import cuda_analyzer

Severity = Literal["error", "warning", "info"]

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
        "short": "32-bit active mask 0xFFFFFFFF in warp primitive",
        "full": (
            "Passing a 32-bit mask (0xffffffff) to __shfl_*_sync, __ballot_sync, "
            "__any_sync, __all_sync, or __activemask leaves lanes 32-63 inactive on Wave64."
        ),
        "help": "Use a 64-bit mask such as `0xFFFFFFFFFFFFFFFFULL` or `~0ULL` (or unmasked HIP variants).",
    },
    "CF-W64-003": {
        "name": "Truncated32BitBallotMask",
        "level": "error",
        "short": "32-bit integer stores 64-bit warp ballot/activemask result",
        "full": (
            "Storing __ballot_sync or __activemask in a 32-bit integer (uint32_t, "
            "unsigned int, unsigned) truncates lanes 32-63 on AMD Wave64."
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


def _mask_cpp_comments_only(source: str) -> str:
    """Replace C/C++ comments with spaces while preserving string literals and newlines."""
    out: list[str] = []
    n = len(source)
    i = 0
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue

        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            continue

        if ch == "R" and nxt == '"':
            j = i + 2
            while j < n and source[j] not in ("(", "\\", "\n", " "):
                j += 1
            if j < n and source[j] == "(":
                delim = source[i + 2 : j]
                end_marker = ")" + delim + '"'
                end_idx = source.find(end_marker, j + 1)
                if end_idx == -1:
                    out.append(source[i:])
                    break
                end_pos = end_idx + len(end_marker)
                out.append(source[i:end_pos])
                i = end_pos
                continue

        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = source[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(source[i])
                    i += 1
                    continue
                if c == quote:
                    break
            continue

        out.append(ch)
        i += 1

    return "".join(out)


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
# Compiled rule regex patterns
# ============================================================

_WARP_SYNC_FN = (
    r"(?:__shfl_(?:up_|down_|xor_)?sync|__ballot_sync|__any_sync|__all_sync|__match_(?:any|all)_sync)"
)
_HEX_MASK_32 = r"0x[fF]{8}(?:[uU](?:[lL]{1,2})?)?"
_EXPR_LHS = r"(?:\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*|\))"
_TYPE_32BIT = (
    r"(?:(?:std::)?u?int32_t|unsigned\s+int|unsigned(?!\s+(?:long|short|char|int128|__int128)))"
)

_W64_001_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(
            r"#\s*define\s+\w*(?:WARP_?SIZE|WARP_?SZ|WARP_?WIDTH|SUBGROUP_?SIZE)\w*\s+32\b",
            re.IGNORECASE,
        ),
        "Hardcoded warp size macro set to 32.",
        "Replace `#define WARP_SIZE 32` with runtime `warpSize` (64 on CDNA Wave64, 32 on RDNA/CUDA).",
    ),
    (
        re.compile(
            r"#\s*define\s+\w*WARP_?MASK\w*\s+(?:31|0x1[fF])\b",
            re.IGNORECASE,
        ),
        "Hardcoded Wave32 warp lane mask (31 / 0x1F).",
        "Compute the lane mask dynamically via `(warpSize - 1)` instead of `31`.",
    ),
    (
        re.compile(
            r"\b(?:(?:constexpr|const|static)\s+)*(?:int|unsigned(?:\s+int)?|size_t|uint32_t|auto)\s+"
            r"(?:k?[Ww]arp_?[Ss]ize|WARP_?SIZE)\s*=\s*32\b"
        ),
        "Hardcoded warp size constant initialized to 32.",
        "Use `warpSize` instead of a compile-time constant `32`.",
    ),
    (
        re.compile(rf"{_EXPR_LHS}\s*&\s*(?P<op>31|0x1[fF])\b"),
        "Bitwise lane extraction `& 31` assumes 32-thread warps.",
        "Use `tid & (warpSize - 1)` or `tid % warpSize` so all 64 lanes are indexed on Wave64.",
    ),
    (
        re.compile(rf"{_EXPR_LHS}\s*%\s*(?P<op>32)\b"),
        "Modulo `% 32` assumes 32-thread warps.",
        "Replace `% 32` with `% warpSize`.",
    ),
    (
        re.compile(rf"{_EXPR_LHS}\s*>>\s*(?P<op>5)\b"),
        "Bitshift `>> 5` divides by 32 and assumes Wave32 warp IDs.",
        "Replace `>> 5` with `/ warpSize` (or `(warpSize == 64 ? 6 : 5)`).",
    ),
    (
        re.compile(
            r"\b(?:shared\w*|sdata\w*|smem\w*)\s*\[[^\]]*(?P<op>/\s*32)\b",
        ),
        "Shared-memory warp indexing divides by hardcoded `32`.",
        "Index shared memory by `tid / warpSize` and size buffers with `blockDim.x / warpSize`.",
    ),
    (
        re.compile(
            r"\b(?:tid|tidx|threadIdx\.x|lane|lane_?id|laneId|warp|warp_?id|warpId|wid|"
            r"blockDim\.x|BLOCK_SIZE|THREADS|num_?warps|nwarps)\b[^;\n]*(?P<op>/\s*32)\b"
        ),
        "Warp/thread math divides by hardcoded `32`.",
        "Replace `/ 32` with `/ warpSize`.",
    ),
    (
        re.compile(
            r"(?:\b(?:warp\w*|wid|lane\w*)\s*=\s*[^;\n]*(?:\*\s*32|<<\s*5)"
            r"|\b(?:warp\w*|wid)\s*\*\s*32\b|\b32\s*\*\s*(?:warp\w*|wid))\b"
        ),
        "Warp offset math multiplies by 32 / shifts by 5.",
        "Multiply by `warpSize` instead of hardcoded `32` or `<< 5`.",
    ),
    (
        re.compile(
            r"\b__shared__\s+[\w:<>]+\s+\w*(?:warp|reduce|sum|sdata|shared)\w*\s*\[\s*32\s*\](?!\s*\[)"
        ),
        "1D per-warp shared-memory array sized to 32 assumes Wave32 or <=32 warps.",
        "Size shared arrays dynamically or for Wave64 (`64` / `blockDim.x / warpSize`).",
    ),
)

_W64_002_CALL_RE = re.compile(
    rf"\b{_WARP_SYNC_FN}\s*\(\s*(?:\([^)]+\)\s*)?(?P<mask>{_HEX_MASK_32})\b"
)
_W64_002_ACTIVEMASK_RE = re.compile(
    rf"(?:__activemask\s*\(\s*\)[^;\n]*\b(?P<mask1>{_HEX_MASK_32})\b"
    rf"|\b(?P<mask2>{_HEX_MASK_32})\b[^;\n]*__activemask\s*\(\s*\))"
)

_W64_003_DECL_RE = re.compile(
    rf"\b(?P<decl>{_TYPE_32BIT})\s+[A-Za-z_]\w*\s*=\s*"
    rf"(?:__ballot_sync\s*\(|__activemask\s*\()"
)
_W64_003_CAST_RE = re.compile(
    rf"(?:\(\s*{_TYPE_32BIT}\s*\)|static_cast\s*<\s*{_TYPE_32BIT}\s*>\s*\()\s*"
    rf"(?:__ballot_sync|__activemask)\s*\("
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

_LAUNCH_BOUNDS_RE = re.compile(r"\b__launch_bounds__\s*\(")
_ASM_RE = re.compile(
    r"\b(?:__asm__|__asm|asm)\s*(?:(?:__volatile__|volatile|inline|goto)\s*)*\("
)

_WMMA_INCLUDE_RE = re.compile(r'#\s*include\s*[<"](?:[^>"]*/)?mma\.h[>"]')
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
) -> None:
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
) -> None:
    """Run AST-based checks via tree-sitter when available."""
    cuda_analyzer._init_tree_sitter()
    parser = cuda_analyzer._ts_parser
    if not cuda_analyzer._ts_available or parser is None:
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
        if node.type == "comment" or node.type in ("string_literal", "raw_string_literal", "char_literal"):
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

    def _visit(node, vars_32bit: set[str]) -> None:
        if node.type == "comment":
            return

        if node.type == "function_definition":
            local_vars: set[str] = set()
            for child in node.children:
                _visit(child, local_vars)
            return

        if node.type == "compound_statement":
            scoped_vars = set(vars_32bit)
            for child in node.children:
                _visit(child, scoped_vars)
            return

        if node.type == "gnu_asm_expression":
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
            )
            # Also detect mma.sync inside asm string literals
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
                        )
            return

        if node.type == "declaration":
            declared = _extract_decl_var_names(node)
            if _is_32bit_decl(node):
                vars_32bit.update(declared)
                for child in node.children:
                    if child.type == "init_declarator":
                        rhs_txt = _text(child)
                        if re.search(r"=\s*(?:__ballot_sync|__activemask)\s*\(", rhs_txt):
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
                                    "32-bit integer stores `__ballot_sync` / `__activemask` result "
                                    "(truncates lanes 32-63 on Wave64)."
                                ),
                                suggestion=_RULE_CATALOG["CF-W64-003"]["help"],
                            )
            else:
                vars_32bit.difference_update(declared)

        if node.type == "assignment_expression":
            children = [c for c in node.children if c.type != "comment"]
            if len(children) >= 3 and children[0].type == "identifier":
                lhs = _text(children[0])
                rhs = _text(children[-1])
                if lhs in vars_32bit and re.match(r"^(?:__ballot_sync|__activemask)\s*\(", rhs):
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
                            f"32-bit variable `{lhs}` stores `__ballot_sync` / `__activemask` "
                            "result (truncates lanes 32-63 on Wave64)."
                        ),
                        suggestion=_RULE_CATALOG["CF-W64-003"]["help"],
                    )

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
                    )
            elif arg_list_node is not None and re.fullmatch(_WARP_SYNC_FN, fn_name):
                args = [
                    c for c in arg_list_node.children
                    if c.type not in ("(", ")", ",", "comment")
                ]
                if args:
                    first_arg = args[0]
                    if first_arg.type == "number_literal" and re.fullmatch(_HEX_MASK_32, _text(first_arg)):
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
                                f"32-bit active mask `{_text(first_arg)}` in `{fn_name}` "
                                "excludes lanes 32-63 on Wave64."
                            ),
                            suggestion=_RULE_CATALOG["CF-W64-002"]["help"],
                        )

        for child in node.children:
            _visit(child, vars_32bit)

    _visit(tree.root_node, set())


def _run_regex_audit(
    source: str,
    filename: str,
    line_index: _LineIndex,
    findings: list[AuditFinding],
    seen: set[tuple[str, int, int]],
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
                )
        return

    code_only = cuda_analyzer._strip_cpp_comments_and_strings(source)
    comments_masked = _mask_cpp_comments_only(source)

    # CF-W64-001: Hardcoded warp size 32 / lane math
    for pattern, msg, suggestion in _W64_001_PATTERNS:
        for m in pattern.finditer(code_only):
            offset = m.start("op") if "op" in m.groupdict() else m.start()
            line, col = line_index.from_char_offset(offset)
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
            )

    # CF-W64-002: 32-bit mask 0xffffffff in warp sync primitives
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
            message=f"32-bit active mask `{m.group('mask')}` in warp primitive excludes lanes 32-63 on Wave64.",
            suggestion=_RULE_CATALOG["CF-W64-002"]["help"],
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
            message=f"32-bit mask `{m.group(grp)}` applied to `__activemask()` truncates Wave64 lanes.",
            suggestion=_RULE_CATALOG["CF-W64-002"]["help"],
        )

    # CF-W64-003: 32-bit declaration / cast storing __ballot_sync or __activemask
    for m in _W64_003_DECL_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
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
                f"32-bit type `{m.group('decl')}` stores `__ballot_sync` / `__activemask` "
                "result (truncates lanes 32-63 on Wave64)."
            ),
            suggestion=_RULE_CATALOG["CF-W64-003"]["help"],
        )
    for m in _W64_003_CAST_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
        _add_finding(
            findings,
            seen,
            line_index,
            rule_id="CF-W64-003",
            severity="error",
            filename=filename,
            line=line,
            column=col,
            message="32-bit cast on `__ballot_sync` / `__activemask` truncates lanes 32-63 on Wave64.",
            suggestion=_RULE_CATALOG["CF-W64-003"]["help"],
        )

    # CF-W64-004: Reduction loop starting at offset = 16 (fallback / snippet mode)
    for m in _W64_004_LOOP_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
        if any(f.rule_id == "CF-W64-004" and f.line == line for f in findings):
            continue
        # Check loop body (up to matching '}' or ';') for __shfl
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
            )

    # CF-PTX-001: Inline PTX (asm / asm volatile / __asm__)
    for m in _ASM_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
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
        )
    for m in _WMMA_PTX_RE.finditer(comments_masked):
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
            message=f"PTX Tensor Core instruction `{m.group(0)}` requires rocWMMA or MFMA.",
            suggestion=_RULE_CATALOG["CF-WMMA-001"]["help"],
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
        )

    # CF-LIB-001: Library migration notes (first occurrence per category per file)
    for _tag, sev, pattern, msg, suggestion in _LIB_RULES:
        m = pattern.search(comments_masked)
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
            )

    # CF-LIB-001: Unsupported nvcc flags (e.g. inline CLI snippets)
    for _tag, pattern, msg, suggestion in _NVCC_FLAG_RULES:
        m = pattern.search(comments_masked)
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
            )


def audit_source(source: str, filename: str = "<input>") -> list[AuditFinding]:
    """Audit a CUDA/HIP/build source string and return sorted deterministic findings."""
    if not source:
        return []

    line_index = _LineIndex(source)
    findings: list[AuditFinding] = []
    seen: set[tuple[str, int, int]] = set()

    if not _is_build_file(filename):
        _run_tree_sitter_audit(source, filename, line_index, findings, seen)

    _run_regex_audit(source, filename, line_index, findings, seen)

    findings.sort(key=lambda f: (f.file, f.line, f.column, f.rule_id))
    return findings


def audit_path(path: Path | str) -> list[AuditFinding]:
    """Audit a single file or recursively scan a directory for CUDA/C++/build files."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Audit path does not exist: {path}")

    if target.is_file():
        text = target.read_text(encoding="utf-8", errors="replace")
        return audit_source(text, filename=target.as_posix())

    root = target.resolve()
    files_to_scan: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        dirnames.sort()
        for fname in sorted(filenames):
            candidate = Path(dirpath) / fname
            if candidate.is_symlink():
                try:
                    resolved = candidate.resolve(strict=True)
                except OSError:
                    continue
                if not resolved.is_relative_to(root):
                    continue
            if fname in _TARGET_FILENAMES or candidate.suffix.lower() in _TARGET_SUFFIXES:
                files_to_scan.append(candidate)

    all_findings: list[AuditFinding] = []
    for file_path in sorted(files_to_scan, key=lambda p: p.as_posix()):
        text = file_path.read_text(encoding="utf-8", errors="replace")
        all_findings.extend(audit_source(text, filename=file_path.as_posix()))

    return all_findings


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
        uri = Path(f.file).as_posix() if f.file != "<input>" else f.file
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

    sarif = {
        "$schema": _SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Crossfire Wave64 Auditor",
                        "version": "1.0.0",
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, indent=2)
