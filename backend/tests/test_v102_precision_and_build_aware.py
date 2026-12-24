"""Regression tests for v1.0.2 precision hardening, Wave64 recall, CDNA grouping, and build-aware mode."""

from __future__ import annotations

import json
from pathlib import Path

from crossfire.analyzers.wave64_auditor import audit_path, audit_source
from crossfire.cli import main as cli_main


def test_w64_002_catches_indirect_32bit_mask_variable() -> None:
    src = (
        "__global__ void k(float* out) {\n"
        "    unsigned mask = 0xffffffff;\n"
        "    float v = __shfl_sync(mask, out[threadIdx.x], 0);\n"
        "    out[threadIdx.x] = v;\n"
        "}\n"
    )
    findings = [
        f
        for f in audit_source(src, "indirect_mask.cu", target="cdna")
        if f.rule_id == "CF-W64-002"
    ]
    assert len(findings) == 1
    assert findings[0].severity == "error"
    assert findings[0].line == 3


def test_w64_004_catches_bit_shift_shuffle_loop_lt5() -> None:
    src = (
        "__global__ void k(float* out) {\n"
        "    float v = out[threadIdx.x];\n"
        "    for (int i = 0; i < 5; ++i) {\n"
        "        v += __shfl_xor(v, 1 << i);\n"
        "    }\n"
        "    out[threadIdx.x] = v;\n"
        "}\n"
    )
    findings = [
        f
        for f in audit_source(src, "shift_loop.cu", target="cdna")
        if f.rule_id == "CF-W64-004"
    ]
    assert len(findings) == 1
    assert findings[0].severity == "error"
    assert findings[0].line == 3


def test_w64_004_allows_wave64_bit_shift_shuffle_loop_lt6() -> None:
    src = (
        "__global__ void k(float* out) {\n"
        "    float v = out[threadIdx.x];\n"
        "    for (int i = 0; i < 6; ++i) {\n"
        "        v += __shfl_xor(v, 1 << i);\n"
        "    }\n"
        "    out[threadIdx.x] = v;\n"
        "}\n"
    )
    findings = [
        f
        for f in audit_source(src, "shift_loop_64.cu", target="cdna")
        if f.rule_id == "CF-W64-004"
    ]
    assert findings == []


def test_w64_001_shared_array_32_is_warning_not_error() -> None:
    src = (
        "__global__ void k(float* out) {\n"
        "    __shared__ float shared[32];\n"
        "    shared[0] = out[0];\n"
        "}\n"
    )
    findings = [
        f
        for f in audit_source(src, "shared32.cu", target="cdna")
        if f.rule_id == "CF-W64-001"
    ]
    assert len(findings) == 1
    assert findings[0].severity == "warning"


def test_w64_001_ignores_non_warp_row_alignment_and_tile_dims() -> None:
    src = (
        "constexpr size_t WARP_TILE_DIM_X = 64;\n"
        "constexpr size_t WARP_TILE_DIM_Y = 32;\n"
        "__global__ void sparse_range(int* offsets, int* range) {\n"
        "    int row_start = offsets[blockIdx.x];\n"
        "    if (blockDim.x == 32) {\n"
        "        int i = row_start - (row_start & 31) + threadIdx.x;\n"
        "        range[i] = i - row_start;\n"
        "    }\n"
        "}\n"
    )
    findings = [
        f
        for f in audit_source(src, "align.cu", target="cdna")
        if f.rule_id == "CF-W64-001"
    ]
    assert findings == []


def test_masking_ignores_libcuda_ptx_isa_and_ptx_available_fallbacks() -> None:
    src = (
        "#if __libcuda_ptx_isa >= 860\n"
        '__device__ void f() { asm volatile("tcgen05.mma.cta_group::1.kind::f16;"); }\n'
        "#endif\n"
        "#ifdef PTX_AVAILABLE\n"
        '__device__ double cvt(float v) { double r; asm("cvt.rn.f64.f32 %0, %1;" : "=d"(r) : "f"(v)); return r; }\n'
        "#else\n"
        "__device__ double cvt(float v) { return double(v); }\n"
        "#endif\n"
        "#ifdef ASYNC_COPY_AVAILABLE\n"
        '__device__ void cp(void* s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g)); }\n'
        "#endif\n"
    )
    findings = audit_source(src, "ptx_guards.cuh", target="cdna")
    assert findings == []


def test_cdna_001_groups_multiple_texture_refs_per_function() -> None:
    src = (
        "__global__ void sample_tex(cudaSurfaceObject_t surf, float4* out) {\n"
        "    float4 v;\n"
        "    surf2Dread(&v, surf, threadIdx.x * 16, 0);\n"
        "    surf2Dwrite(v, surf, threadIdx.x * 16, 0);\n"
        "    out[threadIdx.x] = v;\n"
        "}\n"
        "void host_setup(cudaSurfaceObject_t* s) {\n"
        "    cudaCreateSurfaceObject(s, nullptr);\n"
        "    cudaDestroySurfaceObject(*s);\n"
        "}\n"
    )
    findings = [
        f
        for f in audit_source(src, "surf.cu", target="cdna")
        if f.rule_id == "CF-CDNA-001"
    ]
    assert len(findings) == 2
    assert findings[0].line == 3
    assert "related texture/surface references" in findings[0].message
    assert findings[1].line == 8


def test_zero_setup_header_reachability_downgrades_unverified_headers(tmp_path: Path) -> None:
    live_hdr = tmp_path / "live.cuh"
    live_hdr.write_text("__device__ int f() { return threadIdx.x & 31; }\n", encoding="utf-8")

    cuda_only_hdr = tmp_path / "cuda_only.cuh"
    cuda_only_hdr.write_text("__device__ int g() { return threadIdx.x & 31; }\n", encoding="utf-8")

    tu = tmp_path / "kernel.cu"
    tu.write_text(
        '#include "live.cuh"\n'
        "#ifdef __CUDACC__\n"
        '#include "cuda_only.cuh"\n'
        "#endif\n"
        "__global__ void k() { f(); }\n",
        encoding="utf-8",
    )

    findings = audit_path(tmp_path, target="cdna")
    by_name = {Path(f.file).name: f for f in findings}
    assert by_name["live.cuh"].severity == "error"
    assert by_name["cuda_only.cuh"].severity == "warning"
    assert "header reachability unverified" in by_name["cuda_only.cuh"].message

    single = audit_path(cuda_only_hdr, target="cdna")
    assert len(single) == 1 and single[0].severity == "error"


def test_compile_commands_filters_to_active_hip_translation_units(tmp_path: Path) -> None:
    hip_hdr = tmp_path / "hip_used.cuh"
    hip_hdr.write_text("__device__ int h1() { return threadIdx.x & 31; }\n", encoding="utf-8")

    cuda_hdr = tmp_path / "cuda_unused.cuh"
    cuda_hdr.write_text("__device__ int h2() { return threadIdx.x & 31; }\n", encoding="utf-8")

    hip_tu = tmp_path / "hip_kernel.hip"
    hip_tu.write_text('#include "hip_used.cuh"\n__global__ void k() { h1(); }\n', encoding="utf-8")

    cuda_tu = tmp_path / "cuda_kernel.cu"
    cuda_tu.write_text('#include "cuda_unused.cuh"\n__global__ void k2() { h2(); }\n', encoding="utf-8")

    cc_path = tmp_path / "compile_commands.json"
    cc_path.write_text(
        json.dumps([
            {"directory": str(tmp_path), "file": str(hip_tu), "command": f"hipcc -c {hip_tu}"},
            {"directory": str(tmp_path), "file": str(cuda_tu), "command": f"nvcc -c {cuda_tu}"},
        ]),
        encoding="utf-8",
    )

    findings = audit_path(tmp_path, target="cdna", compile_commands=cc_path)
    files = {Path(f.file).name for f in findings}
    assert files == {"hip_used.cuh"}
    assert all(f.severity == "error" for f in findings)

    rc = cli_main([
        "audit",
        str(tmp_path),
        "--target",
        "cdna",
        "--compile-commands",
        str(cc_path),
        "--fail-on",
        "error",
    ])
    assert rc == 1
