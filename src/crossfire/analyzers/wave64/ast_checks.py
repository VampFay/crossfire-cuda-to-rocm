"""Tree-sitter AST checks and regex rule detectors for Wave64 & ROCm portability."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from crossfire.analyzers.wave64.masking import (
    _GPU_IDENT_RE,
    _HIP_ALIAS_DEFINE_RE,
    _WARP_SIZE_GUARD_RE,
    _find_device_scope_lines,
    _find_pre_rocm7_lines,
    _get_tree_sitter_parser,
    _LineIndex,
    _mask_cpp_comments_only,
    _mask_hash_comments,
    _strip_cpp_comments_and_strings,
)
from crossfire.analyzers.wave64.rules import (
    _RULE_CATALOG,
    AuditFinding,
    Severity,
    TargetArch,
    _add_finding,
    _is_build_file,
    _is_suppressed,
)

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
    r"(?:(?:std::)?u?int32_t|uint32|uint(?![\w])|unsigned\s+int|signed\s+int|"
    r"unsigned(?!\s+(?:long|short|char|int128|__int128))|"
    r"signed(?!\s+(?:long|short|char|int128|__int128))|int)"
)
_WIDE_OR_NARROW_MODIFIER_RE = re.compile(r"\b(?:long|short|char)\s+$")

# (pattern, message, suggestion, requires_device_or_gpu_ident)
_W64_001_PATTERNS: tuple[tuple[re.Pattern[str], str, str, bool], ...] = (
    (
        re.compile(
            r"#\s*define\s+(?:\w*(?:WARP_?SIZE|WARP_?SZ|WARP_?WIDTH|SUBGROUP_?SIZE|"
            r"WAVE_?SIZE|WARP_?LANES?|NUM_?LANES?|LANE_?COUNT)\w*|LANES?)\s+32\b",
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
            r"\b(?:(?:constexpr|const|static)\s+)*"
            r"(?:(?:std::)?u?int32_t|int|unsigned(?:\s+int)?|size_t|auto)\s+"
            r"(?:k?[Ww]arp_?[Ss]ize|WARP_?SIZE|k?[Ww]ave_?[Ss]ize|WAVE_?SIZE|"
            r"k?(?:[Ww]arp_?|[Nn]um_?)?[Ll]anes?|k?[Ll]ane_?[Cc]ount|(?:WARP_|NUM_)?LANES?|LANE_COUNT)"
            r"\s*=\s*32\b"
        ),
        "Hardcoded warp size constant initialized to 32.",
        "Use `warpSize` instead of a compile-time constant `32`.",
        False,
    ),
    (
        re.compile(rf"(?P<lhs>{_EXPR_LHS})\s*&\s*(?P<op>31|0x1[fF])[uUlL]*\b"),
        "Bitwise lane extraction `& 31` assumes 32-thread warps.",
        (
            "If computing a warp lane, use `tid & (warpSize - 1)` or `tid % warpSize` so all 64 lanes "
            "are indexed on Wave64 (keep `& 31` for 32-bit word/bitset packing)."
        ),
        True,
    ),
    (
        re.compile(rf"(?P<lhs>{_EXPR_LHS})\s*%\s*(?P<op>32)[uUlL]*\b"),
        "Modulo `% 32` assumes 32-thread warps.",
        (
            "If computing a warp lane, replace `% 32` with `% warpSize` "
            "(keep `% 32` for 32-bit word/bitset packing)."
        ),
        True,
    ),
    (
        re.compile(rf"(?P<lhs>{_EXPR_LHS})\s*>>\s*(?P<op>5)[uUlL]*\b"),
        "Bitshift `>> 5` divides by 32 and assumes Wave32 warp IDs.",
        (
            "If computing a warp ID, replace `>> 5` with `/ warpSize` (or `(warpSize == 64 ? 6 : 5)`); "
            "keep `>> 5` for 32-bit word/bitset indexing."
        ),
        True,
    ),
    (
        re.compile(
            r"\b(?:shared\w*|sdata\w*|smem\w*)\s*\[[^\]]*(?P<op>/\s*32)[uUlL]*\b",
        ),
        "Shared-memory warp indexing divides by hardcoded `32`.",
        "Index shared memory by `tid / warpSize` and size buffers with `blockDim.x / warpSize`.",
        True,
    ),
    (
        re.compile(
            r"\b(?:tid|tidx|threadIdx\.x|lane|lane_?id|laneId|warp|warp_?id|warpId|wid|"
            r"blockDim\.x|BLOCK_SIZE|THREADS|num_?warps|nwarps)\b[^;\n]*(?P<op>/\s*32)[uUlL]*\b"
        ),
        "Warp/thread math divides by hardcoded `32`.",
        (
            "If computing a warp ID or count, replace `/ 32` with `/ warpSize` "
            "(keep `/ 32` for 32-bit word/bitset indexing)."
        ),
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
    rf"\b{_WARP_SYNC_FN}\s*\(\s*(?:\([^)]+\)\s*)?(?P<mask>{_MASK_32_EXPR}|-\s*1(?![\w.]))"
)
_W64_002_ACTIVEMASK_RE = re.compile(
    rf"(?:__activemask\s*\(\s*\)[^;\n]*(?P<mask1>{_MASK_32_EXPR})"
    rf"|(?P<mask2>{_MASK_32_EXPR})[^;\n]*__activemask\s*\(\s*\))"
)
_W64_002_MASK_VAR_DEF_RE = re.compile(
    rf"(?:#\s*define\s+(?P<mname>[A-Za-z_]\w*)\s+\(?\s*(?P<mval>{_MASK_32_EXPR})\s*\)?(?!\w)"
    rf"|\b(?P<vname>[A-Za-z_]\w*)\s*=\s*(?:\([^)]+\)\s*)?(?P<vval>{_MASK_32_EXPR})(?![0-9A-Fa-f_]|u?ll\b|LL\b))"
)
_W64_002_SYNC_VAR_CALL_RE = re.compile(
    rf"\b{_WARP_SYNC_FN}\s*\(\s*(?:\([^)]+\)\s*)?(?P<mvar>[A-Za-z_]\w*)\s*,"
)
_TILE_DIM_CONST_NAME_RE = re.compile(
    r"(?:^|_)TILE(?:_|$)|(?:^|_)BLOCK_?(?:M|N|K|DIM|SIZE|X|Y)(?:_|$)",
    re.IGNORECASE,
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
_W64_004_LT32_LOOP_RE = re.compile(
    r"\bfor\s*\([^;\n]*;\s*[^;\n]*?(?:<\s*32|<=\s*16|<=\s*31)[uU]?\b[^;\n]*;[^)\n]*\)"
)
_W64_004_WHILE_LT32_RE = re.compile(
    r"\bwhile\s*\([^)\n]*?(?:<\s*32|<=\s*16|<=\s*31)[uU]?\b[^)\n]*\)"
)
_W64_004_SHIFT_LOOP_RE = re.compile(
    r"\b(?:for\s*\([^;\n]*;\s*|while\s*\(\s*)(?P<var>[A-Za-z_]\w*)\s*(?:<\s*5|<=\s*4)[uU]?\b[^)\n]*\)"
)
_ANY_CONST_32_MACRO_RE = re.compile(
    r"#\s*define\s+(?P<name>[A-Za-z_]\w*)\s+\(?\s*32[uU]?\s*\)?\s*(?://.*|/\*.*\*/)?$",
    re.MULTILINE,
)
_ANY_CONST_32_DECL_RE = re.compile(
    r"\b(?:(?:constexpr|const|static)\s+)+"
    r"(?:(?:std::)?u?int32_t|int|unsigned(?:\s+int)?|size_t|auto)\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*=\s*32[uU]?\b"
)
_WARP_OR_LANE_IDENT_RE = re.compile(
    r"\b(?:threadIdx(?:\.[xyz])?|tid\w*|lane\w*|warp\w*|wid\b|subwarp\w*)\b",
    re.IGNORECASE,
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
    r"\b(?P<lit>1[uU]?|0x0*1[uU]?)\b\s*<<\s*"
    r"(?P<rhs>\((?:[^()\n]|\([^()\n]*\))+\)|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)"
)
_LANE_SHIFT_RHS_RE = re.compile(
    r"\b(?:lane\w*|threadIdx(?:\.[xyz])?|tid\w*|src_?lane|warp_?lane)\b",
    re.IGNORECASE,
)
_WIDE_SHIFT_CAST_RE = re.compile(
    r"(?:(?:std::)?u?int64_t|unsigned\s+long\s+long|size_t|uintptr_t|[A-Za-z_]\w*mask\w*_t)"
    r"\s*(?:\)\s*|>\s*\(\s*)?$"
)
_BOUNDED_MOD32_END_RE = re.compile(r"%\s*32[uU]?\s*$")
_BOUNDED_AND31_END_RE = re.compile(r"&\s*(?:31|0[xX]1[fF])[uU]?\s*$")
_BITPACK_EXTRACT_32_RE = re.compile(
    r"\[[^\]]*(?:/\s*32|>>\s*5)\b[^\]]*\]\s*>>\s*\(?[^;\n)]*(?:%\s*32|&\s*(?:31|0[xX]1[fF]))\b"
)
_BITPACK_WORD_ASSIGN_RE = re.compile(
    r"\[[^\]]*(?:/\s*32|>>\s*5)\b[^\]]*\]\s*(?:\|=|&=|\^=)"
)
_BITPACK_ATOMIC_WORD_RE = re.compile(
    r"\batomic(?:Or|And|Xor)\s*\(\s*&?\s*[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s*"
    r"\[[^\]]*(?:/\s*32|>>\s*5)\b[^\]]*\]"
)


def _strip_outer_parens(expr: str) -> str:
    """Strip balanced enclosing parentheses only when the first '(' matches the last ')'."""
    s = expr.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        matched_end = False
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    matched_end = idx == len(s) - 1
                    break
        if matched_end:
            s = s[1:-1].strip()
        else:
            break
    return s


def _top_level_ops(expr: str) -> str:
    """Return characters in ``expr`` that lie outside any parentheses/brackets."""
    depth = 0
    out: list[str] = []
    for ch in expr:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _is_bounded_32bit_shift_rhs(
    rhs: str,
    const32_names: frozenset[str] = frozenset(),
) -> bool:
    """Return True if a shift RHS is statically bounded to [0, 31] via `% 32` or `& 31`."""
    inner = _strip_outer_parens(rhs)
    top = _top_level_ops(inner)
    # Operators with lower C precedence than bitwise `&`: ^ | ? : ,
    if _BOUNDED_AND31_END_RE.search(top) and not any(op in top for op in ("^", "|", "?", ":", ",")):
        return True
    # Operators with lower C precedence than `%`: + - << >> & ^ | ? : ,
    if not any(op in top for op in ("+", "-", "<", ">", "&", "^", "|", "?", ":", ",")):
        if _BOUNDED_MOD32_END_RE.search(top):
            return True
        if const32_names:
            m_mod = re.search(r"%\s*([A-Za-z_]\w*)\s*$", top)
            if m_mod and m_mod.group(1) in const32_names:
                return True
    return False


def _is_bitpacking_32bit_line(line_txt: str) -> bool:
    """Return True if ``line_txt`` is a 32-bit word/bitset packing or bit-test idiom."""
    if (
        _BITPACK_WORD_ASSIGN_RE.search(line_txt)
        or _BITPACK_ATOMIC_WORD_RE.search(line_txt)
        or _BITPACK_EXTRACT_32_RE.search(line_txt)
    ):
        return True
    for m in _LANE_SHIFT_RE.finditer(line_txt):
        if _is_bounded_32bit_shift_rhs(m.group("rhs")):
            return True
    return False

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


_GPU_SUFFIXES = frozenset({".cu", ".cuh", ".hip"})
_GPU_CONTEXT_MARKER_RE = re.compile(
    r"\b(?:__global__|__device__|__CUDA_ARCH__|__HIP_DEVICE_COMPILE__|"
    r"threadIdx|blockIdx|blockDim|gridDim|warpSize|"
    r"__shfl_(?:down|up|xor)?(?:_sync)?|__ballot(?:_sync)?|__activemask|"
    r"cuda_runtime\.h|hip_runtime\.h)\b|<<<"
)
_CPU_ASM_RE = re.compile(
    r"\b(?:pause|mfence|lfence|sfence|cpuid|rdtsc|xchg|cmpxchg|lock\s+|"
    r"dmb\s+|dsb\s+|isb|yield|wfe|sev|mrs\s+|msr\s+|rep\s+nop)\b|"
    r"%%(?:[er]?[abcd]x|[er]?[sd]i|[er]?[bs]p|r[89]|r1[0-5]|xmm|ymm)",
    re.IGNORECASE,
)


def _is_amdgpu_inline_asm(asm_text: str) -> bool:
    """Return True if an inline assembly block clearly targets AMDGPU ISA rather than PTX."""
    if _PTX_OPCODE_RE.search(asm_text):
        return False
    return bool(
        _AMDGPU_ASM_OPCODE_RE.search(asm_text)
        or _AMDGPU_ASM_CONSTRAINT_RE.search(asm_text)
    )


def _is_ptx_inline_asm(filename: str, source: str, asm_text: str) -> bool:
    """Return True only when an inline asm block is plausibly NVIDIA PTX rather than host CPU or AMDGPU asm."""
    if _is_amdgpu_inline_asm(asm_text):
        return False
    if _PTX_OPCODE_RE.search(asm_text):
        return True
    suffix = Path(filename).suffix.lower()
    if suffix in _GPU_SUFFIXES:
        return not bool(_CPU_ASM_RE.search(asm_text))
    if not _GPU_CONTEXT_MARKER_RE.search(source):
        return False
    return not bool(_CPU_ASM_RE.search(asm_text))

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

    def _for_header_text(for_node) -> str:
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
        return " ".join(header_parts)

    def _for_wave32_shfl_kind(for_node) -> str | None:
        header = _for_header_text(for_node)
        if _W64_004_LOOP_RE.search(header):
            return "halving16"
        if _W64_004_LT32_LOOP_RE.search(header):
            return "lt32"
        return None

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
            if _is_ptx_inline_asm(filename, source, asm_txt):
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

        if node.type in ("while_statement", "do_statement") and _contains_shfl(node):
            cond_txt = ""
            for child in node.children:
                if child.type in ("condition_clause", "parenthesized_expression"):
                    cond_txt = _text(child)
                    break
            if re.search(r"(?:<\s*32|<=\s*16|<=\s*31)[uU]?\b", cond_txt):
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
                    message=(
                        "Warp-shuffle `while` loop hardcodes a Wave32 bound (`< 32` / `<= 16` / `<= 31`), "
                        "missing lanes 32-63 on Wave64."
                    ),
                    suggestion=(
                        "Use `warpSize` (e.g. `offset < warpSize` or `offset = warpSize / 2`) "
                        "instead of a hardcoded 32-lane bound."
                    ),
                    suppressed_lines=suppressed_lines,
                    ignore_rules=ignore_rules,
                    cuda_only_lines=cuda_only_lines,
                )

        if node.type == "for_statement" and _contains_shfl(node):
            loop_kind = _for_wave32_shfl_kind(node)
            if loop_kind is not None:
                line, col = line_index.from_ts_point(node.start_point)
                if loop_kind == "halving16":
                    msg = "Warp-shuffle reduction loop starts at `offset = 16` (misses stride 32 on Wave64)."
                    sug = _RULE_CATALOG["CF-W64-004"]["help"]
                else:
                    msg = (
                        "Warp-shuffle loop hardcodes a Wave32 bound (`< 32` / `<= 16` / `<= 31`), "
                        "missing lanes 32-63 on Wave64."
                    )
                    sug = "Use `warpSize` (e.g. `offset < warpSize` or `offset = warpSize / 2`) instead of a hardcoded 32-lane bound."
                _add_finding(
                    findings,
                    seen,
                    line_index,
                    rule_id="CF-W64-004",
                    severity="error",
                    filename=filename,
                    line=line,
                    column=col,
                    message=msg,
                    suggestion=sug,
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
        is_shared_32_arr = "1D per-warp shared-memory array" in msg
        rule_sev: Severity = "warning" if is_shared_32_arr else "error"
        for m in pattern.finditer(code_only):
            offset = m.start("op") if "op" in m.groupdict() else m.start()
            line, col = line_index.from_char_offset(offset)
            if needs_device:
                line_txt = code_lines[line - 1] if 0 <= line - 1 < len(code_lines) else ""
                if _WARP_SIZE_GUARD_RE.search(line_txt):
                    continue
                if _is_bitpacking_32bit_line(line_txt):
                    continue
                if "lhs" in m.groupdict() and m.group("lhs") is not None:
                    lhs_txt = m.group("lhs")
                    assign_lhs = line_txt.split("=", 1)[0] if "=" in line_txt else ""
                    if not (
                        _GPU_IDENT_RE.search(lhs_txt)
                        or _WARP_OR_LANE_IDENT_RE.search(lhs_txt)
                        or _WARP_OR_LANE_IDENT_RE.search(assign_lhs)
                    ):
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
                severity=rule_sev,
                filename=filename,
                line=line,
                column=col,
                message=msg,
                suggestion=suggestion,
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )

    # CF-W64-001 (usage-based): any `= 32` constant used in warp/lane math or __shfl* bounds
    const32_defs: dict[str, tuple[int, int]] = {}
    for pat in (_ANY_CONST_32_MACRO_RE, _ANY_CONST_32_DECL_RE):
        for cm in pat.finditer(code_only):
            cname = cm.group("name")
            if _TILE_DIM_CONST_NAME_RE.search(cname):
                continue
            c_line, c_col = line_index.from_char_offset(cm.start())
            if c_line in cuda_only_lines:
                continue
            if any(f.rule_id == "CF-W64-001" and f.line == c_line for f in findings):
                continue
            const32_defs.setdefault(cname, (c_line, c_col))

    if const32_defs:
        has_shfl_in_file = bool(_SHFL_CALL_RE.search(code_only))
        for cname, (c_line, c_col) in const32_defs.items():
            esc = re.escape(cname)
            lane_math_re = re.compile(
                rf"(?:%|/|&)\s*(?:\(\s*)?\b{esc}\b(?:\s*-\s*1)?\b"
            )
            warp_mul_re = re.compile(
                rf"(?:\b(?:warp\w*|wid|lane\w*)\s*\*\s*\b{esc}\b"
                rf"|\b{esc}\b\s*\*\s*(?:warp\w*|wid|lane\w*)\b)"
            )
            shfl_use_re = re.compile(rf"\b__shfl\w*\s*\([^;\n]*\b{esc}\b")
            shfl_loop_re = re.compile(
                rf"\b(?:for|while)\s*\([^)\n]*\b{esc}\b[^)\n]*\)"
            )
            bitpack_const_re = re.compile(
                rf"\[[^\]]*/\s*{esc}\b[^\]]*\]\s*(?:\|=|&=|\^=)"
                rf"|\batomic(?:Or|And|Xor)\s*\([^;\n]*/\s*{esc}\b"
                rf"|\b1[uU]?\s*<<\s*\(?[^;\n)]*%\s*{esc}\b"
            )
            used_as_warp = False
            for idx_ln, raw_ln in enumerate(code_lines, start=1):
                if idx_ln in cuda_only_lines or idx_ln == c_line:
                    continue
                if cname not in raw_ln:
                    continue
                if _WARP_SIZE_GUARD_RE.search(raw_ln) or _is_bitpacking_32bit_line(raw_ln):
                    continue
                if bitpack_const_re.search(raw_ln):
                    continue
                if (
                    (_WARP_OR_LANE_IDENT_RE.search(raw_ln) and lane_math_re.search(raw_ln))
                    or warp_mul_re.search(raw_ln)
                    or shfl_use_re.search(raw_ln)
                ):
                    used_as_warp = True
                    break
            if not used_as_warp and has_shfl_in_file:
                for lm in shfl_loop_re.finditer(code_only):
                    l_line, _ = line_index.from_char_offset(lm.start())
                    if l_line in cuda_only_lines:
                        continue
                    tail = code_only[lm.end() :]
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
                        used_as_warp = True
                        break
            if used_as_warp:
                _add_finding(
                    findings,
                    seen,
                    line_index,
                    rule_id="CF-W64-001",
                    severity="error",
                    filename=filename,
                    line=c_line,
                    column=c_col,
                    message=(
                        f"Constant `{cname} = 32` is used in warp/lane math or shuffle bounds "
                        "(breaks on AMD CDNA Wave64 where `warpSize` is 64)."
                    ),
                    suggestion="Use runtime `warpSize` instead of a compile-time constant `32` for warp/lane math.",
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
    mask32_vars: dict[str, str] = {}
    for mm in _W64_002_MASK_VAR_DEF_RE.finditer(code_only):
        m_line, _ = line_index.from_char_offset(mm.start())
        if m_line in cuda_only_lines:
            continue
        vname = mm.group("mname") or mm.group("vname")
        vval = (mm.group("mval") or mm.group("vval") or "").strip()
        if vname and vval:
            mask32_vars[vname] = vval
    if mask32_vars:
        for cm in _W64_002_SYNC_VAR_CALL_RE.finditer(code_only):
            mvar = cm.group("mvar")
            if mvar not in mask32_vars:
                continue
            line, col = line_index.from_char_offset(cm.start("mvar"))
            if any(f.rule_id == "CF-W64-002" and f.line == line for f in findings):
                continue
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
                    f"32-bit active mask variable `{mvar}` (`{mask32_vars[mvar]}`) in warp primitive "
                    "excludes lanes 32-63 on Wave64."
                ),
                suggestion=_RULE_CATALOG["CF-W64-002"]["help"],
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )

    # CF-W64-003: 32-bit declaration / cast storing __ballot / __ballot_sync / __activemask
    for m in _W64_003_DECL_RE.finditer(code_only):
        prefix = code_only[max(0, m.start() - 24) : m.start()]
        if _WIDE_OR_NARROW_MODIFIER_RE.search(prefix):
            continue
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

    for m in _W64_004_LT32_LOOP_RE.finditer(code_only):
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
                message=(
                    "Warp-shuffle loop hardcodes a Wave32 bound (`< 32` / `<= 16` / `<= 31`), "
                    "missing lanes 32-63 on Wave64."
                ),
                suggestion=(
                    "Use `warpSize` (e.g. `offset < warpSize` or `offset = warpSize / 2`) "
                    "instead of a hardcoded 32-lane bound."
                ),
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )

    for m in _W64_004_WHILE_LT32_RE.finditer(code_only):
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
                message=(
                    "Warp-shuffle `while` loop hardcodes a Wave32 bound (`< 32` / `<= 16` / `<= 31`), "
                    "missing lanes 32-63 on Wave64."
                ),
                suggestion=(
                    "Use `warpSize` (e.g. `offset < warpSize` or `offset = warpSize / 2`) "
                    "instead of a hardcoded 32-lane bound."
                ),
                suppressed_lines=suppressed_lines,
                ignore_rules=ignore_rules,
                cuda_only_lines=cuda_only_lines,
            )

    for m in _W64_004_SHIFT_LOOP_RE.finditer(code_only):
        line, col = line_index.from_char_offset(m.start())
        if any(f.rule_id == "CF-W64-004" and f.line == line for f in findings):
            continue
        loop_var = m.group("var")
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
        shift_stride_re = re.compile(
            rf"\b__shfl(?:_(?:up|down|xor))?(?:_sync)?\s*\([^;\n]*1[uU]?\s*<<\s*\(?[^;\n)]*\b{re.escape(loop_var)}\b"
        )
        if shift_stride_re.search(body_snippet):
            _add_finding(
                findings,
                seen,
                line_index,
                rule_id="CF-W64-004",
                severity="error",
                filename=filename,
                line=line,
                column=col,
                message=(
                    f"Warp-shuffle shift loop (`{loop_var} < 5` / `<= 4` with `1 << {loop_var}`) "
                    "stops at stride 16 and misses stride 32 on Wave64."
                ),
                suggestion=(
                    "Iterate up to `warpSize` (e.g. `for (int off = 1; off < warpSize; off <<= 1)` "
                    "or `off = warpSize / 2; off > 0; off >>= 1`)."
                ),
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
        if _is_bounded_32bit_shift_rhs(rhs, frozenset(const32_defs.keys())):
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

    # CF-CDNA-001: Hardware texture/surface calls grouped per enclosing function/scope
    if target != "rdna" and "CF-CDNA-001" not in ignore_rules:
        cdna_sev: Severity = "error" if target == "cdna" else "warning"
        func_spans: list[tuple[int, int]] = []
        if parsed_tree is not None:
            _src_b, _tree = parsed_tree
            _stack = [_tree.root_node]
            while _stack:
                _n = _stack.pop()
                if _n.type == "function_definition":
                    func_spans.append((_n.start_point[0] + 1, _n.end_point[0] + 1))
                else:
                    _stack.extend(_n.children)
            func_spans.sort()

        def _cdna_scope_key(ln: int) -> int:
            for idx_s, (s_lo, s_hi) in enumerate(func_spans, start=1):
                if s_lo <= ln <= s_hi:
                    return idx_s
            return 0

        def _cdna_priority(tok: str) -> int:
            if tok.startswith(("tex", "surf")):
                return 0
            if "Create" in tok or "Bind" in tok:
                return 1
            return 2

        grouped_cdna: dict[int, list[tuple[int, int, str]]] = {}
        for m in _CDNA_TEXTURE_RE.finditer(code_only):
            line, col = line_index.from_char_offset(m.start())
            if line in suppressed_lines or line in cuda_only_lines:
                continue
            scope_k = _cdna_scope_key(line)
            grouped_cdna.setdefault(scope_k, []).append((line, col, m.group(0)))

        for _scope_k, items in sorted(grouped_cdna.items(), key=lambda kv: kv[1][0][0]):
            best_line, best_col, best_tok = min(
                items, key=lambda it: (_cdna_priority(it[2]), it[0], it[1])
            )
            extra = len(items) - 1
            extra_note = (
                f" (+{extra} related texture/surface reference{'s' if extra != 1 else ''} in this scope)"
                if extra > 0
                else ""
            )
            _add_finding(
                findings,
                seen,
                line_index,
                rule_id="CF-CDNA-001",
                severity=cdna_sev,
                filename=filename,
                line=best_line,
                column=best_col,
                message=(
                    f"Hardware texture/image construct `{best_tok}`{extra_note} is unsupported on "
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
        if not _is_ptx_inline_asm(filename, source, asm_body):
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

