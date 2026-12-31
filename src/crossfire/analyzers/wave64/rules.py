"""Wave64 audit data models, rule catalog, configuration, and baseline filtering."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from crossfire.analyzers.wave64.masking import _LineIndex

Severity = Literal["error", "warning", "info"]
TargetArch = Literal["cdna", "rdna", "all"]

_VALID_TARGETS: frozenset[str] = frozenset({"cdna", "rdna", "all"})
_W64_CDNA_ONLY_RULES: frozenset[str] = frozenset({
    "CF-W64-001",
    "CF-W64-003",
    "CF-W64-004",
    "CF-W64-005",
    "CF-W64-006",
})
_TARGET_SUFFIXES = frozenset(
    {
        ".cu", ".cuh", ".hip", ".h", ".hh", ".hpp", ".hxx",
        ".inl", ".inc", ".ipp", ".tpp", ".c", ".cc", ".cpp", ".cxx",
    }
)
SCAN_INCOMPLETE_RULE = "CF-SCAN-001"
GFX_WAVE_SIZE: dict[str, int] = {
    "gfx906": 64,
    "gfx908": 64,
    "gfx90a": 64,
    "gfx942": 64,
    "gfx950": 64,
    "gfx1010": 32,
    "gfx1030": 32,
    "gfx1100": 32,
    "gfx1101": 32,
    "gfx1102": 32,
    "gfx1200": 32,
    "gfx1201": 32,
    "gfx1250": 32,
}


def resolve_arches_to_target(arches: Sequence[str]) -> TargetArch:
    """Map explicit gfx targets (e.g. gfx942, gfx1250) to wave64/wave32 audit target."""
    waves: set[int] = set()
    for raw in arches:
        arch = raw.strip().lower()
        if not arch:
            continue
        if arch in GFX_WAVE_SIZE:
            waves.add(GFX_WAVE_SIZE[arch])
        elif arch.startswith("gfx9"):
            waves.add(64)
        elif arch.startswith(("gfx10", "gfx11", "gfx12")):
            waves.add(32)
        else:
            raise ValueError(f"Unsupported gfx architecture: {raw!r}")
    if not waves:
        return "all"
    if waves == {64}:
        return "cdna"
    if waves == {32}:
        return "rdna"
    return "all"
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
        "help": (
            "Use `warpSize` dynamically instead of literal 32/31/5 for warp/lane math "
            "(keep literal `32` for 32-bit word/bitset packing)."
        ),
    },
    "CF-W64-002": {
        "name": "Narrow32BitWarpMask",
        "level": "error",
        "short": "32-bit active mask (0xFFFFFFFF / ~0u / UINT_MAX) in warp primitive",
        "full": (
            "Passing a 32-bit mask (0xffffffff, ~0u, UINT_MAX) to __shfl_*_sync, "
            "__ballot_sync, __any_sync, __all_sync, or __activemask fails to compile "
            "in HIP on all AMD GPUs (Wave32 and Wave64) and leaves lanes 32-63 inactive on Wave64."
        ),
        "help": "Use a 64-bit mask such as `0xFFFFFFFFFFFFFFFFULL` or `~0ULL` (or unmasked HIP variants).",
    },
    "CF-W64-003": {
        "name": "Truncated32BitBallotMask",
        "level": "error",
        "short": "32-bit integer stores 64-bit warp ballot/activemask result",
        "full": (
            "Storing __ballot, __ballot_sync, or __activemask in a 32-bit integer "
            "(int, int32_t, uint32_t, unsigned int, unsigned) truncates lanes 32-63 on AMD Wave64."
        ),
        "help": "Store the mask in `uint64_t` or `unsigned long long`.",
    },
    "CF-W64-004": {
        "name": "WarpShuffleReductionStartsAt16",
        "level": "error",
        "short": "Warp-shuffle loop hardcodes Wave32 offset or < 32 bound",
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
        "help": (
            "Use a 64-bit literal (`1ULL << lane`) for warp-lane masks so shifts >= 32 remain valid "
            "(keep 32-bit `1u << (idx % 32)` only for 32-bit word/bitset packing)."
        ),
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


_EXTRA_SARIF_RULES: dict[str, dict[str, str]] = {
    "CF-HIP-001": {
        "name": "HipPlatformMacroBeforeRuntimeHeader",
        "level": "error",
        "short": "__HIP_PLATFORM_AMD__ checked before hip_runtime.h is included",
        "full": "__HIP_PLATFORM_AMD__ is undefined until <hip/hip_runtime.h> is included, so preprocessor guards placed above that include silently take the CUDA branch.",
        "help": "Move #include <hip/hip_runtime.h> above any __HIP_PLATFORM_AMD__ preprocessor checks.",
    },
    "CF-SCAN-001": {
        "name": "IncompleteAuditScan",
        "level": "error",
        "short": "Audit could not complete cleanly on one or more inputs",
        "full": "One or more source files failed to read or parse, or no source files were selected for analysis.",
        "help": "Check target paths, exclude globs, compile_commands.json, and unreadable source files.",
    },
}
