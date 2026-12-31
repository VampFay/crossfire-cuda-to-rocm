"""Regression tests for v1.1.1 audit fixes."""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import patch

from crossfire.analyzers.wave64 import audit_source
from crossfire.analyzers.wave64.rules import resolve_arches_to_target
from crossfire.cli import main


def test_precommit_hook_matches_cuda_files() -> None:
    cfg = Path(".pre-commit-hooks.yaml").read_text(encoding="utf-8")
    assert "types_or:" not in cfg
    m = re.search(r"files:\s*(.+)", cfg)
    assert m is not None
    pat = re.compile(m.group(1).strip())
    assert pat.search("kernels/attn.cu")
    assert pat.search("include/warp.cuh")
    assert pat.search("src/kernel.hip")


def test_ballot_sync_32bit_mask_fails_on_wave32_and_rdna() -> None:
    code = """
__global__ void k(int *out) {
    unsigned int m = __ballot_sync(0xffffffff, threadIdx.x > 0);
    out[threadIdx.x] = (int)m;
}
"""
    for arch in ("gfx1250", "gfx1100"):
        target = resolve_arches_to_target([arch])
        findings = audit_source(code, "k.cu", target=target)
        assert any(f.rule_id == "CF-W64-002" and f.severity == "error" for f in findings), arch
    rdna_findings = audit_source(code, "k.cu", target="rdna")
    assert any(f.rule_id == "CF-W64-002" and f.severity == "error" for f in rdna_findings)


def test_cpu_inline_asm_in_c_and_h_produces_zero_ptx_errors() -> None:
    redis_like = """
#include <stdint.h>
static inline void cpu_pause(void) {
    __asm__ __volatile__("pause" ::: "memory");
}
static inline void arm_barrier(void) {
    __asm__ volatile("dmb ish" ::: "memory");
}
"""
    assert audit_source(redis_like, "atomicvar.h", target="all") == []
    assert audit_source(redis_like, "sqlite3.c", target="all") == []

    gpu_ptx = """
__device__ unsigned int lane_id() {
    unsigned int ret;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(ret));
    return ret;
}
"""
    findings = audit_source(gpu_ptx, "lane.cu", target="all")
    assert any(f.rule_id == "CF-PTX-001" for f in findings)
    header_ptx = audit_source(gpu_ptx, "lane.h", target="all")
    assert any(f.rule_id == "CF-PTX-001" for f in header_ptx)


def test_cf_hip_001_allows_hipcc_fallback_guard() -> None:
    valid_guard = """
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define USE_HIP 1
#endif
#include <hip/hip_runtime.h>
"""
    findings = audit_source(valid_guard, "compat.h", target="all")
    assert not any(f.rule_id == "CF-HIP-001" for f in findings)

    invalid_guard = """
#ifdef __HIP_PLATFORM_AMD__
#define USE_HIP 1
#endif
#include <hip/hip_runtime.h>
"""
    bad_findings = audit_source(invalid_guard, "compat.h", target="all")
    assert any(f.rule_id == "CF-HIP-001" for f in bad_findings)


def test_cli_missing_optional_dep_returns_friendly_exit_2(capsys) -> None:
    with patch("crossfire.cli._handle_port", side_effect=ModuleNotFoundError("No module named 'openai'", name="openai")):
        rc = main(["port", "samples/cuda/01_warp_reduce.cu", "--no-sandbox"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "crossfire-rocm[agent]" in err
