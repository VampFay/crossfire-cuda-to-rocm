"""Regression tests for v1.1.0 per-gfx targets, #ifndef defaults, CF-HIP-001, and lean packaging."""

from __future__ import annotations

from pathlib import Path

import pytest

from crossfire import __version__
from crossfire.analyzers.wave64 import audit_source, format_sarif
from crossfire.analyzers.wave64.rules import resolve_arches_to_target
from crossfire.cli import main as cli_main


def test_version_matches_v110() -> None:
    assert __version__ == "1.1.1"


def test_resolve_arches_to_target_cdna4_vs_cdna5_and_rdna() -> None:
    assert resolve_arches_to_target(["gfx942"]) == "cdna"
    assert resolve_arches_to_target(["gfx90a", "gfx950"]) == "cdna"
    assert resolve_arches_to_target(["gfx1250"]) == "rdna"
    assert resolve_arches_to_target(["gfx1100", "gfx1250"]) == "rdna"
    assert resolve_arches_to_target(["gfx942", "gfx1250"]) == "all"
    with pytest.raises(ValueError, match="Unsupported gfx architecture"):
        resolve_arches_to_target(["sm_90"])


def test_cli_arch_flag_routes_cdna5_as_wave32_and_rejects_bad_arch(tmp_path: Path) -> None:
    cu = tmp_path / "k.cu"
    cu.write_text(
        "__global__ void k(int *out) { out[threadIdx.x] = threadIdx.x & 31; }\n",
        encoding="utf-8",
    )
    assert cli_main(["audit", str(cu), "--arch", "gfx942", "--fail-on", "error"]) == 1
    assert cli_main(["audit", str(cu), "--arch", "gfx1250", "--fail-on", "error"]) == 0
    assert cli_main(["audit", str(cu), "--arch", "sm_90"]) == 2


def test_ifndef_default_zero_does_not_mask_guarded_kernel() -> None:
    src = (
        "#ifndef USE_FAST_KERNEL\n"
        "#define USE_FAST_KERNEL 0\n"
        "#endif\n"
        "#if USE_FAST_KERNEL\n"
        "__global__ void k(int *out) { out[threadIdx.x] = threadIdx.x % 32; }\n"
        "#endif\n"
    )
    ids = {f.rule_id for f in audit_source(src, "guarded.cu", target="cdna")}
    assert "CF-W64-001" in ids


def test_cf_hip_001_detects_platform_macro_before_hip_runtime_include() -> None:
    bad = (
        "#ifdef __HIP_PLATFORM_AMD__\n"
        "#define MODE 1\n"
        "#endif\n"
        "#include <hip/hip_runtime.h>\n"
    )
    findings = [f for f in audit_source(bad, "bad.hip") if f.rule_id == "CF-HIP-001"]
    assert len(findings) == 1
    assert findings[0].severity == "error"
    assert findings[0].line == 1

    good = (
        "#include <hip/hip_runtime.h>\n"
        "#ifdef __HIP_PLATFORM_AMD__\n"
        "#define MODE 1\n"
        "#endif\n"
    )
    assert [f for f in audit_source(good, "good.hip") if f.rule_id == "CF-HIP-001"] == []

    hdr_only = (
        "#ifdef __HIP_PLATFORM_AMD__\n"
        "#define MODE 1\n"
        "#endif\n"
    )
    assert [f for f in audit_source(hdr_only, "hdr.cuh") if f.rule_id == "CF-HIP-001"] == []
    sarif = format_sarif(findings)
    assert "CF-HIP-001" in sarif
