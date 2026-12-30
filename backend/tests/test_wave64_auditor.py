"""Comprehensive tests for the Wave64 & HIP migration static auditor."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from crossfire.analyzers.wave64_auditor import (
    AuditFinding,
    audit_path,
    audit_source,
    filter_against_baseline,
    finding_fingerprint,
    format_json,
    format_sarif,
    format_terminal,
    load_audit_config,
)


def _rule_ids(findings: list[AuditFinding]) -> list[str]:
    return [f.rule_id for f in findings]


# ============================================================
# Individual Rule Tests (positive & negative cases)
# ============================================================


class TestWave64Rules:
    def test_cf_w64_001_positive_cases(self):
        src = (
            "#define WARP_SIZE 32\n"
            "__global__ void k(int* out, float* in) {\n"
            "    __shared__ float shared[32];\n"
            "    int tid = threadIdx.x;\n"
            "    int lane1 = tid & 31;\n"
            "    int lane2 = tid % 32;\n"
            "    int warp1 = tid >> 5;\n"
            "    shared[tid / 32] = in[tid];\n"
            "    out[tid] = lane1 + lane2 + warp1 + (int)shared[0];\n"
            "}\n"
        )
        findings = [f for f in audit_source(src) if f.rule_id == "CF-W64-001"]
        lines = {f.line for f in findings}
        # Line 3 (__shared__ float shared[32]) is a warning; all lane/warp math lines are errors
        assert all(
            f.severity == ("warning" if f.line == 3 else "error") for f in findings
        )
        assert {1, 3, 5, 6, 7, 8}.issubset(lines)

    def test_cf_w64_001_negative_cases(self):
        src = (
            "#define N 32\n"
            "#define TILE_DIM 32\n"
            "// #define WARP_SIZE 32\n"
            "__global__ void k(float* out, const float* in) {\n"
            "    __shared__ float tile[32][32];\n"
            "    int tid = threadIdx.x;\n"
            "    int lane = tid % warpSize;\n"
            "    int warp = tid / warpSize;\n"
            "    tile[tid & (warpSize - 1)][0] = in[tid];\n"
            "    out[warp] = tile[lane][0];\n"
            "}\n"
        )
        assert "CF-W64-001" not in _rule_ids(audit_source(src))

    def test_cf_w64_002_positive_cases(self):
        src = (
            "__device__ int warp_ops(int val, int pred) {\n"
            "    int a = __shfl_down_sync(0xffffffff, val, 16);\n"
            "    int b = __shfl_xor_sync(0xFFFFFFFF, val, 1);\n"
            "    int c = __shfl_up_sync(0xFFFFFFFFu, val, 2);\n"
            "    int d = __shfl_sync(0xffffffff, val, 0);\n"
            "    uint64_t m = __ballot_sync(0xFFFFFFFF, pred);\n"
            "    int any_v = __any_sync(0xffffffff, pred);\n"
            "    int all_v = __all_sync(0xFFFFFFFF, pred);\n"
            "    uint64_t act = __activemask() & 0xffffffff;\n"
            "    return a + b + c + d + any_v + all_v + (int)m + (int)act;\n"
            "}\n"
        )
        findings = [f for f in audit_source(src) if f.rule_id == "CF-W64-002"]
        assert all(f.severity == "error" for f in findings)
        assert {f.line for f in findings} == {2, 3, 4, 5, 6, 7, 8, 9}

    def test_cf_w64_002_negative_cases(self):
        src = (
            "__device__ int warp_ops_ok(int val, int pred) {\n"
            "    int a = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, val, 32);\n"
            "    int b = __shfl_sync(~0ULL, val & 0xFFFFFFFF, 0);\n"
            "    uint64_t m = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, pred);\n"
            "    return a + b + (int)m;\n"
            "}\n"
        )
        assert "CF-W64-002" not in _rule_ids(audit_source(src))

    def test_cf_w64_003_positive_cases(self):
        src = (
            "__device__ void ballot_types(int pred) {\n"
            "    uint32_t m1 = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, pred);\n"
            "    unsigned int m2 = __activemask();\n"
            "    unsigned m3 = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, pred);\n"
            "    uint32_t m4;\n"
            "    m4 = __activemask();\n"
            "}\n"
        )
        findings = [f for f in audit_source(src) if f.rule_id == "CF-W64-003"]
        assert all(f.severity == "error" for f in findings)
        assert {f.line for f in findings} == {2, 3, 4, 6}

    def test_cf_w64_003_negative_cases(self):
        src = (
            "__device__ void ballot_types_ok(int pred) {\n"
            "    uint64_t m1 = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, pred);\n"
            "    unsigned long long m2 = __activemask();\n"
            "    auto m3 = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, pred);\n"
            "    uint64_t m4;\n"
            "    m4 = __activemask();\n"
            "}\n"
        )
        assert "CF-W64-003" not in _rule_ids(audit_source(src))

    def test_cf_w64_004_positive_and_negative(self):
        bad = (
            "__device__ float reduce_bad(float val) {\n"
            "    for (int offset = 16; offset > 0; offset /= 2) {\n"
            "        val += __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, val, offset);\n"
            "    }\n"
            "    return val;\n"
            "}\n"
        )
        bad_findings = [f for f in audit_source(bad) if f.rule_id == "CF-W64-004"]
        assert len(bad_findings) == 1
        assert bad_findings[0].severity == "error"
        assert bad_findings[0].line == 2

        good = (
            "__device__ float reduce_good(float val) {\n"
            "    for (int offset = warpSize / 2; offset > 0; offset /= 2) {\n"
            "        val += __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, val, offset);\n"
            "    }\n"
            "    for (int i = 16; i > 0; i /= 2) {\n"
            "        val += (float)i;\n"
            "    }\n"
            "    return val;\n"
            "}\n"
        )
        assert "CF-W64-004" not in _rule_ids(audit_source(good))

    def test_cf_attr_001_launch_bounds(self):
        bad = "__global__ __launch_bounds__(256, 2) void k(float* x) { x[0] = 1.0f; }\n"
        findings = [f for f in audit_source(bad) if f.rule_id == "CF-ATTR-001"]
        assert len(findings) == 1
        assert findings[0].severity == "warning"
        assert findings[0].line == 1

        good = "__global__ __launch_bounds__(256) void k(float* x) { x[0] = 1.0f; }\n"
        assert "CF-ATTR-001" not in _rule_ids(audit_source(good))

    def test_cf_ptx_001_without_literal_ptx_string(self):
        bad = (
            "__device__ unsigned int get_lane() {\n"
            "    unsigned int lane;\n"
            '    asm("mov.u32 %0, %%laneid;" : "=r"(lane));\n'
            '    asm volatile("bar.sync 0;");\n'
            '    __asm__("membar.gl;");\n'
            "    return lane;\n"
            "}\n"
        )
        findings = [f for f in audit_source(bad) if f.rule_id == "CF-PTX-001"]
        assert all(f.severity == "error" for f in findings)
        assert {f.line for f in findings} == {3, 4, 5}

        good = (
            "// asm volatile(\"bar.sync 0;\");\n"
            "int asm_counter(int plasma) { return plasma + 1; }\n"
        )
        assert "CF-PTX-001" not in _rule_ids(audit_source(good))

    def test_cf_wmma_001_positive_and_negative(self):
        bad = (
            "#include <mma.h>\n"
            "__global__ void gemm() {\n"
            "    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a;\n"
            '    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0}, {%1}, {%2}, {%3};");\n'
            "}\n"
        )
        findings = [f for f in audit_source(bad) if f.rule_id == "CF-WMMA-001"]
        assert len(findings) >= 3
        assert all(f.severity == "error" for f in findings)
        assert {1, 3, 4}.issubset({f.line for f in findings})

        good = (
            "#include <rocwmma/rocwmma.hpp>\n"
            "// Previously used nvcuda::wmma and mma.h\n"
            "__global__ void gemm_hip() {\n"
            "    rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, half, rocwmma::row_major> a;\n"
            "}\n"
        )
        assert "CF-WMMA-001" not in _rule_ids(audit_source(good))

    def test_cf_cg_001_positive_and_negative(self):
        bad = (
            "__global__ void cg_kernel() {\n"
            "    auto block = cooperative_groups::this_thread_block();\n"
            "    auto tile32 = cooperative_groups::tiled_partition<32>(block);\n"
            "    auto tile16 = cooperative_groups::tiled_partition<16>(block);\n"
            "}\n"
        )
        findings = [f for f in audit_source(bad) if f.rule_id == "CF-CG-001"]
        assert all(f.severity == "warning" for f in findings)
        assert {f.line for f in findings} == {3, 4}

        good = (
            "__global__ void cg_ok() {\n"
            "    auto block = cooperative_groups::this_thread_block();\n"
            "    auto tile64 = cooperative_groups::tiled_partition<64>(block);\n"
            "}\n"
        )
        assert "CF-CG-001" not in _rule_ids(audit_source(good))

    def test_cf_lib_001_libraries_and_nvcc_flags(self):
        cu_src = (
            "#include <cudnn.h>\n"
            "#include <cublasLt.h>\n"
            "#include <cufft.h>\n"
            "#include <curand_kernel.h>\n"
            "#include <nccl.h>\n"
            "void setup(cudaResourceDesc* desc) {\n"
            "    cublasSetMathMode(nullptr, CUBLAS_TF32_TENSOR_OP_MATH);\n"
            "}\n"
        )
        findings = [f for f in audit_source(cu_src, "libs.cu") if f.rule_id == "CF-LIB-001"]
        assert len(findings) == 7
        assert all(f.severity in ("warning", "info") for f in findings)
        combined = " ".join(f"{f.message} {f.suggestion}" for f in findings)
        for keyword in ("MIOpen", "hipBLASLt", "TF32", "hipFFT", "hipRAND", "RCCL", "hipResourceDesc"):
            assert keyword in combined

        cmake_src = (
            "# -gencode arch=compute_70,code=sm_70 (commented out)\n"
            "set(CMAKE_CUDA_FLAGS \"--maxregcount=64 -gencode arch=compute_80,code=sm_80 --use_fast_math -Xptxas=-v\")\n"
        )
        cmake_findings = [
            f for f in audit_source(cmake_src, "CMakeLists.txt") if f.rule_id == "CF-LIB-001"
        ]
        assert len(cmake_findings) == 4
        assert all(f.line == 2 for f in cmake_findings)

        setup_py = (
            "extra_compile_args={'nvcc': ['--use_fast_math', '-Xptxas=-dlcm=ca', '-gencode=arch=compute_80,code=sm_80', '--maxregcount=32']}\n"
        )
        setup_findings = [
            f for f in audit_source(setup_py, "setup.py") if f.rule_id == "CF-LIB-001"
        ]
        assert len(setup_findings) == 4

        clean_cu = "void ok(hipResourceDesc* desc) {}\n"
        assert "CF-LIB-001" not in _rule_ids(audit_source(clean_cu, "clean.cu"))


# ============================================================
# UTF-8 Line/Column Precision & Path Scanning
# ============================================================


class TestUtf8OffsetsAndPathScan:
    def test_utf8_comments_preserve_exact_line_and_column(self):
        src = (
            "// Header — arrow → more text —→\n"
            "/* — → */ asm volatile(\"bar.sync 0;\");\n"
            "/* — → */ __global__ __launch_bounds__(256, 2) void k() {}\n"
        )
        findings = audit_source(src, "utf8.cu")
        ptx = next(f for f in findings if f.rule_id == "CF-PTX-001")
        attr = next(f for f in findings if f.rule_id == "CF-ATTR-001")

        # Line 2: "/* — → */ " is 10 characters -> `asm` starts at 1-indexed col 11
        assert ptx.line == 2
        assert ptx.column == src.splitlines()[1].index("asm") + 1

        # Line 3: `__launch_bounds__` exact 1-indexed character column
        assert attr.line == 3
        assert attr.column == src.splitlines()[2].index("__launch_bounds__") + 1

    def test_audit_path_samples_cuda_catches_custom_reduce(self):
        samples_dir = Path(__file__).resolve().parent.parent.parent / "samples" / "cuda"
        findings = audit_path(samples_dir)
        matches = [
            f
            for f in findings
            if f.file.endswith("06_custom_reduce.cu") and f.line == 8 and f.rule_id == "CF-W64-001"
        ]
        assert len(matches) == 1
        assert "#define WARP_SIZE 32" in matches[0].snippet

    def test_audit_path_skips_symlinks_outside_root(self, tmp_path: Path):
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        outside_file = outside_dir / "secret.cu"
        outside_file.write_text("#define WARP_SIZE 32\n", encoding="utf-8")

        scan_root = tmp_path / "repo"
        scan_root.mkdir()
        (scan_root / "clean.cu").write_text("__global__ void ok() {}\n", encoding="utf-8")
        (scan_root / "README.md").write_text("#define WARP_SIZE 32\n", encoding="utf-8")

        symlink_path = scan_root / "escaped.cu"
        os.symlink(outside_file, symlink_path)

        findings = audit_path(scan_root)
        assert findings == []

    def test_audit_path_scans_supported_build_and_header_files(self, tmp_path: Path):
        (tmp_path / "kernel.cuh").write_text("#define WARP_SIZE 32\n", encoding="utf-8")
        (tmp_path / "Makefile").write_text("NVCC_FLAGS := --use_fast_math\n", encoding="utf-8")
        findings = audit_path(tmp_path)
        assert {f.rule_id for f in findings} == {"CF-W64-001", "CF-LIB-001"}


# ============================================================
# Output Formatters (Terminal, JSON, SARIF 2.1.0)
# ============================================================


class TestFormatters:
    def test_format_terminal_and_json(self):
        findings = audit_source("#define WARP_SIZE 32\n", "reduce.cu")
        term = format_terminal(findings)
        assert "reduce.cu:1:1" in term
        assert "CF-W64-001" in term
        assert "Summary:" in term

        assert "0 findings" in format_terminal([])

        data = json.loads(format_json(findings))
        assert data["summary"]["total"] == 1
        assert data["summary"]["errors"] == 1
        assert data["findings"][0]["rule_id"] == "CF-W64-001"
        assert data["findings"][0]["file"] == "reduce.cu"
        assert data["findings"][0]["line"] == 1
        assert data["findings"][0]["column"] == 1

    def test_format_sarif_2_1_0_schema_structure(self):
        src = (
            "#define WARP_SIZE 32\n"
            "#include <cufft.h>\n"
            "__global__ __launch_bounds__(256, 2) void k() {}\n"
        )
        findings = audit_source(src, "kernel.cu")
        sarif = json.loads(format_sarif(findings))

        assert sarif["version"] == "2.1.0"
        assert "$schema" in sarif and "sarif-schema-2.1.0" in sarif["$schema"]
        assert isinstance(sarif["runs"], list) and len(sarif["runs"]) == 1

        run = sarif["runs"][0]
        driver = run["tool"]["driver"]
        assert isinstance(driver["rules"], list) and len(driver["rules"]) >= 16
        rule_ids = {r["id"] for r in driver["rules"]}
        assert {
            "CF-W64-001",
            "CF-W64-002",
            "CF-W64-003",
            "CF-W64-004",
            "CF-W64-005",
            "CF-W64-006",
            "CF-W64-007",
            "CF-ATTR-001",
            "CF-PTX-001",
            "CF-WMMA-001",
            "CF-CG-001",
            "CF-CDNA-001",
            "CF-ARCH-001",
            "CF-FP8-001",
            "CF-ROCM-001",
            "CF-LIB-001",
        }.issubset(rule_ids)

        results = run["results"]
        assert len(results) == len(findings)
        for res in results:
            assert res["ruleId"] in rule_ids
            assert res["level"] in ("error", "warning", "note")
            loc = res["locations"][0]["physicalLocation"]
            assert loc["artifactLocation"]["uri"] == "kernel.cu"
            assert loc["region"]["startLine"] >= 1
            assert loc["region"]["startColumn"] >= 1
        assert any(r["level"] == "note" for r in results)


# ============================================================
# False-Positive Elimination Tests
# ============================================================


class TestFalsePositiveElimination:
    def test_fp_host_32_math_not_flagged(self):
        src = (
            "int align_batch(int batch_size) {\n"
            "    int aligned = (batch_size & 31);\n"
            "    int chunks = batch_size >> 5;\n"
            "    int rem = batch_size % 32;\n"
            "    int groups = batch_size / 32;\n"
            "    int scaled = batch_size * 32;\n"
            "    int shifted = batch_size << 5;\n"
            "    return aligned + chunks + rem + groups + scaled + shifted;\n"
            "}\n"
            "int main() {\n"
            "    return align_batch(64);\n"
            "}\n"
        )
        assert audit_source(src, "host.cu") == []

        dev_src = (
            "__global__ void k(int n) {\n"
            "    int x = threadIdx.x;\n"
            "    int lane = x & 31;\n"
            "    int wid = x >> 5;\n"
            "    if (wid < n) {}\n"
            "    (void)lane;\n"
            "}\n"
        )
        dev_ids = _rule_ids(audit_source(dev_src, "dev.cu"))
        assert dev_ids.count("CF-W64-001") >= 2

    def test_fp_already_guarded_hip_branch_skipped(self):
        src = (
            "__device__ int warp_sum(int val) {\n"
            "#ifdef __HIP_PLATFORM_AMD__\n"
            "    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {\n"
            "        val += __shfl_down(val, offset);\n"
            "    }\n"
            "#else\n"
            "    for (int offset = 16; offset > 0; offset >>= 1) {\n"
            "        val += __shfl_down_sync(0xffffffff, val, offset);\n"
            "    }\n"
            "#endif\n"
            "    return val;\n"
            "}\n"
            "__device__ unsigned long long active_lanes() {\n"
            "#if defined(__HIP_PLATFORM_AMD__)\n"
            "    return __ballot(1);\n"
            "#else\n"
            "    return __ballot_sync(0xFFFFFFFFu, 1);\n"
            "#endif\n"
            "}\n"
        )
        assert audit_source(src, "guarded.cu") == []

        # Unguarded code after the #endif must still be flagged.
        unguarded = src + "__global__ void unguarded(int v) {\n    __shfl_down_sync(0xffffffff, v, 1);\n}\n"
        ids = _rule_ids(audit_source(unguarded, "mixed.cu"))
        assert "CF-W64-002" in ids

    def test_inline_crossfire_ignore_comments(self):
        src = (
            "__device__ void f(int val) {\n"
            "    unsigned m = __activemask(); // crossfire-ignore\n"
            "    int lane_val = __shfl_down_sync(0xFFFFFFFF, val, threadIdx.x & 31); "
            "// crossfire-ignore: CF-W64-001\n"
            "    int full_ok = __shfl_down_sync(0xFFFFFFFF, val, threadIdx.x & 31); "
            "// crossfire-ignore: CF-W64-001, CF-W64-002\n"
            "    (void)m; (void)lane_val; (void)full_ok;\n"
            "}\n"
        )
        findings = audit_source(ignored_src := src, "ignored.cu")
        assert len(findings) == 1
        assert findings[0].rule_id == "CF-W64-002"
        assert findings[0].line == 3
        del ignored_src

    def test_fp_device_non_warp_bitmath_and_guarded_ternary_not_flagged(self):
        src = (
            "__global__ void conv(int width, int height, int stride_bytes, unsigned qh) {\n"
            "    int w = (width & 31);\n"
            "    int h = (height >> 5);\n"
            "    int qs1 = (qh >> 5) & 0x00001000;\n"
            "    if (stride_bytes % 32 != 0) {}\n"
            "    (void)w; (void)h; (void)qs1;\n"
            "}\n"
            "__device__ int subwarp_guarded(int lane, int warp_size) {\n"
            "    int sub = warp_size > 32 ? lane / 32 : 0;\n"
            "    int slane = warp_size > 32 ? lane % 32 : lane;\n"
            "    return sub + slane;\n"
            "}\n"
        )
        assert [f for f in audit_source(src, "dev_fp.cu") if f.rule_id == "CF-W64-001"] == []

    def test_fp_amdgpu_inline_asm_and_ggml_hip_guards(self):
        src = (
            "#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)\n"
            "__device__ void nv_prefetch(const void *p) {\n"
            '    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));\n'
            "}\n"
            "#endif\n"
            "__device__ void amd_dot(float &acc, int v, int u) {\n"
            '    asm volatile("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(v), "v"(u));\n'
            "}\n"
        )
        assert [f for f in audit_source(src, "amd_asm.cu") if f.rule_id == "CF-PTX-001"] == []

    def test_no_duplicate_ast_and_regex_findings_on_same_line(self):
        src = (
            "__global__ void mma_and_ballot(int pred) {\n"
            "    const unsigned int m = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, pred);\n"
            '    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0}, {%1};");\n'
            "    (void)m;\n"
            "}\n"
        )
        findings = audit_source(src, "dedup.cu")
        assert len([f for f in findings if f.rule_id == "CF-W64-003"]) == 1
        assert len([f for f in findings if f.rule_id == "CF-WMMA-001"]) == 1

    def test_fp_cutlass_mma_header_and_string_literal_symbols_not_flagged(self):
        src = (
            '#include "cutlass/arch/mma.h"\n'
            "__global__ void log_msg() {\n"
            '    const char* s = "Uses TF32 and __nv_fp8_e4m3 in prose";\n'
            "    (void)s;\n"
            "}\n"
        )
        assert audit_source(src, "cutlass_example.cu", target="cdna") == []

    def test_fp_project_hip_guards_alias_defines_cdna_branch_and_rocm_version_guard(self):
        bnb_style = (
            "#if BNB_HIP\n"
            "#if defined(__GFX9__)\n"
            "#define BNB_WARP_SIZE 64\n"
            "#else\n"
            "#define BNB_WARP_SIZE 32\n"
            "#endif\n"
            "#include <hipblaslt/hipblaslt.h>\n"
            "#else\n"
            "#define BNB_WARP_SIZE 32\n"
            "#include <cublasLt.h>\n"
            "#include <mma.h>\n"
            "__device__ void f(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o); }\n"
            "#endif\n"
        )
        assert audit_source(bnb_style, "bnb_guard.cuh", target="cdna") == []

        faiss_style = (
            "#ifdef USE_AMD_ROCM\n"
            "#if ROCM_VERSION_MAJOR < 7\n"
            "#if __AMDGCN_WAVEFRONT_SIZE == 32u\n"
            "constexpr int kWarpSize = 32;\n"
            "#else\n"
            "constexpr int kWarpSize = 64;\n"
            "#endif\n"
            "#else\n"
            "constexpr __device__ int kWarpSize = 64;\n"
            "#endif\n"
            "#else\n"
            '__device__ void ptx_load(uint8_t* p) { unsigned r; asm("ld.global.cs.u8 %0, [%1];" : "=r"(r) : "l"(p)); }\n'
            "#endif\n"
        )
        assert audit_source(faiss_style, "faiss_guard.cuh", target="cdna") == []

        alias_style = (
            "#if BUILD_HIP\n"
            "#define cublasLtHandle_t hipblasLtHandle_t\n"
            "#endif\n"
            "int run(cublasLtHandle_t handle) { return handle != nullptr; }\n"
        )
        assert [f for f in audit_source(alias_style, "py_iface.cpp", target="cdna") if f.rule_id == "CF-LIB-001"] == []


# ============================================================
# Wave 4 Rule Precision Tests
# ============================================================


class TestNewWave64AndDomainRules:
    def test_cf_w64_002_unsigned_and_uint_max_masks(self):
        src = (
            "__device__ void g(int v, int p) {\n"
            "    v = __shfl_xor_sync(~0u, v, 1);\n"
            "    v = __shfl_sync(~0U, v, 0);\n"
            "    int any_p = __any_sync(0xFFFFFFFFu, p);\n"
            "    int all_p = __all_sync(0xFFFFFFFFU, p);\n"
            "    unsigned long long b = __ballot_sync(UINT_MAX, p);\n"
            "    (void)any_p; (void)all_p; (void)b;\n"
            "}\n"
        )
        findings = [f for f in audit_source(src, "masks.cu") if f.rule_id == "CF-W64-002"]
        assert len(findings) == 5

        safe = (
            "__device__ unsigned long long safe(int p) {\n"
            "    return __ballot_sync(0xFFFFFFFFFFFFFFFFULL, p);\n"
            "}\n"
        )
        assert [f for f in audit_source(safe, "safe.cu") if f.rule_id == "CF-W64-002"] == []

    def test_cf_w64_005_32bit_intrinsics_on_ballot(self):
        src = (
            "__device__ int count_lanes(int p) {\n"
            "    int direct = __popc(__ballot_sync(0xFFFFFFFFFFFFFFFFULL, p));\n"
            "    uint64_t mask = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, p);\n"
            "    int a = __popc(mask);\n"
            "    int b = __ffs(mask);\n"
            "    int c = __clz(mask);\n"
            "    unsigned d = __brev(mask);\n"
            "    return direct + a + b + c + (int)d;\n"
            "}\n"
        )
        findings = [f for f in audit_source(src, "bitintr.cu") if f.rule_id == "CF-W64-005"]
        assert len(findings) == 5
        assert all(f.severity == "error" for f in findings)

        safe = (
            "__device__ int safe_count(int p) {\n"
            "    uint64_t mask = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, p);\n"
            "    int a = __popcll(mask);\n"
            "    int b = __ffsll(mask);\n"
            "    int c = __clzll(mask);\n"
            "    unsigned long long d = __brevll(mask);\n"
            "    return a + b + c + (int)d;\n"
            "}\n"
        )
        assert [f for f in audit_source(safe, "safe.cu") if f.rule_id == "CF-W64-005"] == []

    def test_unmasked_ballot_cf_w64_003_and_cf_w64_005(self):
        src_005 = "__device__ int count_unmasked(int p) {\n    return __popc(__ballot(p));\n}\n"
        ids_005 = _rule_ids(audit_source(src_005, "ballot005.cu"))
        assert "CF-W64-005" in ids_005

        src_003 = "__device__ unsigned mask_unmasked(int p) {\n    uint32_t m = __ballot(p);\n    return m;\n}\n"
        ids_003 = _rule_ids(audit_source(src_003, "ballot003.cu"))
        assert "CF-W64-003" in ids_003

        safe_src = (
            "__device__ int safe_unmasked(int p) {\n"
            "    unsigned long long m = __ballot(p);\n"
            "    return __popcll(m);\n"
            "}\n"
        )
        safe_ids = _rule_ids(audit_source(safe_src, "ballot_safe.cu"))
        assert "CF-W64-003" not in safe_ids
        assert "CF-W64-005" not in safe_ids

    def test_cf_w64_006_32bit_lane_bitshift(self):
        src = (
            "__global__ void shift_k(unsigned long long *out) {\n"
            "    unsigned lane = threadIdx.x;\n"
            "    unsigned m1 = (1 << lane);\n"
            "    unsigned m2 = (1u << lane_id);\n"
            "    unsigned m3 = (1U << threadIdx.x);\n"
            "    out[0] = m1 | m2 | m3;\n"
            "}\n"
        )
        findings = [f for f in audit_source(src, "shift.cu") if f.rule_id == "CF-W64-006"]
        assert len(findings) == 3
        assert all(f.severity == "error" for f in findings)

        safe = (
            "__global__ void safe_shift(unsigned long long *out) {\n"
            "    unsigned lane = threadIdx.x;\n"
            "    uint64_t ok1 = (1ULL << lane);\n"
            "    uint64_t ok2 = ((uint64_t)1 << lane);\n"
            "    unsigned const_ok = (1u << 4);\n"
            "    out[0] = ok1 | ok2 | const_ok;\n"
            "}\n"
        )
        assert [f for f in audit_source(safe, "safe.cu") if f.rule_id == "CF-W64-006"] == []

        typedef_cast = (
            "__device__ uint64_t ok_mask(int lane) {\n"
            "    return ((ggml_cuda_thread_mask_t)1 << lane);\n"
            "}\n"
        )
        assert [f for f in audit_source(typedef_cast, "mask_t.cu") if f.rule_id == "CF-W64-006"] == []

        explicit_u32 = "__device__ uint32_t bad_mask(int lane) {\n    return ((uint32_t)1 << lane);\n}\n"
        assert len([f for f in audit_source(explicit_u32, "u32.cu") if f.rule_id == "CF-W64-006"]) == 1

    def test_cf_w64_007_partial_syncwarp(self):
        src = (
            "__global__ void sync_k(unsigned mask) {\n"
            "    __syncwarp(0x0000FFFF);\n"
            "    __syncwarp(mask);\n"
            "    __syncwarp();\n"
            "    __syncwarp(0xFFFFFFFF);\n"
            "    __syncwarp(0xFFFFFFFFFFFFFFFFULL);\n"
            "}\n"
        )
        findings = [f for f in audit_source(src, "syncwarp.cu") if f.rule_id == "CF-W64-007"]
        assert len(findings) == 2
        assert {f.line for f in findings} == {2, 3}
        assert all(f.severity == "warning" for f in findings)

    def test_cf_cdna_001_target_modes(self):
        src = (
            "__global__ void tex_k(cudaTextureObject_t tex, float *out) {\n"
            "    float v = tex2D<float>(tex, 0.5f, 0.5f);\n"
            "    out[0] = v;\n"
            "}\n"
        )
        cdna = [f for f in audit_source(src, "tex.cu", target="cdna") if f.rule_id == "CF-CDNA-001"]
        all_t = [f for f in audit_source(src, "tex.cu", target="all") if f.rule_id == "CF-CDNA-001"]
        rdna = [f for f in audit_source(src, "tex.cu", target="rdna") if f.rule_id == "CF-CDNA-001"]

        assert len(cdna) == 1 and cdna[0].severity == "error"
        assert "related texture/surface reference" in cdna[0].message
        assert len(all_t) == 1 and all_t[0].severity == "warning"
        assert rdna == []

    def test_cf_arch_001_hopper_and_async_copy(self):
        src = (
            "#include <cuda/pipeline>\n"
            "__global__ void cp_k(void *dst, const void *src, CUtensorMap tmap) {\n"
            "    __pipeline_memcpy_async(dst, src, 16);\n"
            "    cuda::memcpy_async(dst, src, 16);\n"
            '    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src));\n'
            "    (void)tmap;\n"
            "}\n"
            "void host_tma() { cuTensorMapEncodeTiled(); }\n"
        )
        findings = [f for f in audit_source(src, "hopper.cu") if f.rule_id == "CF-ARCH-001"]
        assert len(findings) >= 5
        assert all(f.severity == "error" for f in findings)

    def test_cf_fp8_001_precision_warning(self):
        src = (
            "#include <cuda_fp8.h>\n"
            "__device__ void fp8_fn(__nv_fp8_e4m3 a, __nv_fp8_e5m2 b) {\n"
            "    (void)a; (void)b;\n"
            "}\n"
        )
        findings = [f for f in audit_source(src, "fp8.cu") if f.rule_id == "CF-FP8-001"]
        assert len(findings) == 3
        assert all(f.severity == "warning" for f in findings)

    def test_cf_rocm_001_deprecated_wavefront_size_macro(self):
        src = (
            "#if __AMDGCN_WAVEFRONT_SIZE__ == 64\n"
            "constexpr int W = __AMDGCN_WAVEFRONT_SIZE;\n"
            "#endif\n"
        )
        findings = [f for f in audit_source(src, "rocm7.cu") if f.rule_id == "CF-ROCM-001"]
        assert len(findings) == 1
        assert all(f.severity == "warning" for f in findings)

    def test_p0_suffixes_uint_negative_mask_and_fail_closed(self, tmp_path):
        from crossfire.analyzers.wave64 import audit_path
        from crossfire.cli import main as cli_main
        pos = (
            "__global__ void k(int p) {\n"
            "    unsigned lane = threadIdx.x % 32u;\n"
            "    uint m = __ballot_sync(-1, p);\n"
            "    (void)lane; (void)m;\n"
            "}\n"
        )
        ids = {f.rule_id for f in audit_source(pos, "k.hip")}
        assert {"CF-W64-001", "CF-W64-002", "CF-W64-003"}.issubset(ids)
        neg = "__device__ int n() { return __popc(__activemask()) - 1; }\n"
        w64_002 = [f for f in audit_source(neg, "n.cu") if f.rule_id == "CF-W64-002"]
        assert w64_002 == []
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        inc = audit_path(empty_dir)
        assert len(inc) == 1 and inc[0].rule_id == "CF-SCAN-001"
        assert cli_main(["audit", str(empty_dir), "--fail-on", "none"]) == 4

    def test_target_rdna_skips_wave64_only_rules_and_all_annotates_cdna_wave64(self):
        src = (
            "#define WARP_SIZE 32\n"
            "__global__ void w32_kernel(int *out, int p) {\n"
            "    int val = threadIdx.x;\n"
            "    uint32_t m = __ballot_sync(0xFFFFFFFF, p);\n"
            "    int bits = __popc(m);\n"
            "    uint32_t lane_bit = (1u << threadIdx.x);\n"
            "    for (int offset = 16; offset > 0; offset >>= 1) {\n"
            "        val += __shfl_down_sync(0xFFFFFFFF, val, offset);\n"
            "    }\n"
            "    __syncwarp(0x0000FFFF);\n"
            "    out[threadIdx.x] = val + bits + (int)lane_bit;\n"
            "}\n"
        )
        rdna_findings = audit_source(src, "wave32.cu", target="rdna")
        rdna_ids = {f.rule_id for f in rdna_findings}
        for w64_rule in (
            "CF-W64-001",
            "CF-W64-002",
            "CF-W64-003",
            "CF-W64-004",
            "CF-W64-005",
            "CF-W64-006",
        ):
            assert w64_rule not in rdna_ids
        assert "CF-W64-007" in rdna_ids

        cdna_findings = audit_source(src, "wave32.cu", target="cdna")
        cdna_ids = {f.rule_id for f in cdna_findings}
        assert {
            "CF-W64-001",
            "CF-W64-002",
            "CF-W64-003",
            "CF-W64-004",
            "CF-W64-005",
            "CF-W64-006",
            "CF-W64-007",
        }.issubset(cdna_ids)

        all_findings = audit_source(src, "wave32.cu", target="all")
        assert all(
            "(CDNA Wave64)" in f.message
            for f in all_findings
            if f.rule_id in {
                "CF-W64-001",
                "CF-W64-002",
                "CF-W64-003",
                "CF-W64-004",
                "CF-W64-005",
                "CF-W64-006",
            }
        )


# ============================================================
# Config Loading & Lightweight Import Tests
# ============================================================


class TestAuditConfigAndLightweightImport:
    def test_pyproject_tool_crossfire_config_applied(self, tmp_path):
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "demo"\nversion = "0.1.0"\n'
            '[tool.crossfire]\n'
            'target = "cdna"\n'
            'ignore = ["CF-LIB-001"]\n'
            'exclude = ["vendor/**"]\n',
            encoding="utf-8",
        )
        vendor_dir = tmp_path / "vendor"
        vendor_dir.mkdir()
        (vendor_dir / "third_party.cu").write_text("#define WARP_SIZE 32\n", encoding="utf-8")
        (tmp_path / "kernel.cu").write_text(
            "#include <cufft.h>\n"
            "__global__ void k(cudaTextureObject_t t, float *o) {\n"
            "    o[0] = tex2D<float>(t, 0.5f, 0.5f);\n"
            "}\n",
            encoding="utf-8",
        )

        cfg = load_audit_config(tmp_path)
        assert cfg.target == "cdna"
        assert "CF-LIB-001" in cfg.ignore
        assert "vendor/**" in cfg.exclude

        findings = audit_path(tmp_path)
        files = {Path(f.file).name for f in findings}
        ids = {f.rule_id for f in findings}
        assert "third_party.cu" not in files
        assert "CF-LIB-001" not in ids
        assert "CF-CDNA-001" in ids
        assert all(f.severity == "error" for f in findings if f.rule_id == "CF-CDNA-001")

    def test_crossfire_toml_config_applied(self, tmp_path):
        (tmp_path / "crossfire.toml").write_text(
            'target = "rdna"\nignore = ["CF-ATTR-001"]\nexclude = ["build/**"]\n',
            encoding="utf-8",
        )
        (tmp_path / "tex.cu").write_text(
            "__global__ __launch_bounds__(256, 2) void k(cudaTextureObject_t t, float *o) {\n"
            "    o[0] = tex2D<float>(t, 0.5f, 0.5f);\n"
            "}\n",
            encoding="utf-8",
        )
        findings = audit_path(tmp_path)
        assert findings == []

    def test_wave64_auditor_imports_without_loguru_or_cuda_analyzer(self):
        code = (
            "import sys\n"
            "sys.modules['loguru'] = None\n"
            "sys.modules['crossfire.analyzers.cuda_analyzer'] = None\n"
            "import crossfire.analyzers.wave64_auditor as wa\n"
            "res = wa.audit_source('#define WARP_SIZE 32\\n', 'x.cu')\n"
            "assert res and res[0].rule_id == 'CF-W64-001'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}"


class TestBaselineDebtGating:
    def test_finding_fingerprint_ignores_line_shifts_and_whitespace(self, tmp_path):
        f_base = AuditFinding(
            rule_id="CF-W64-001",
            severity="error",
            file=str((tmp_path / "src" / "kernel.cu").resolve()),
            line=10,
            column=5,
            snippet="  int   lane  =  threadIdx.x  &  31;  ",
            message="msg",
            suggestion="sug",
        )
        f_shifted = AuditFinding(
            rule_id="CF-W64-001",
            severity="error",
            file="src/kernel.cu",
            line=15,
            column=9,
            snippet="int lane = threadIdx.x & 31;",
            message="msg",
            suggestion="sug",
        )
        assert finding_fingerprint(f_base, base_dir=tmp_path) == finding_fingerprint(
            f_shifted, base_dir=tmp_path
        )

    def test_filter_against_baseline_suppresses_shifted_lines_keeps_new_debt(self, tmp_path):
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        kfile = src_dir / "reduce.cu"
        kfile.write_text(
            "__global__ void r(int* o) {\n"
            "    int lane = threadIdx.x & 31;\n"
            "    o[0] = lane;\n"
            "}\n",
            encoding="utf-8",
        )
        baseline_findings = audit_path(tmp_path, target="cdna")
        baseline_json = tmp_path / "baseline.json"
        baseline_json.write_text(format_json(baseline_findings), encoding="utf-8")

        # Shift existing line down by 5 lines -> should still be suppressed
        kfile.write_text(
            "\n\n\n\n\n"
            "__global__ void r(int* o) {\n"
            "    int lane = threadIdx.x & 31;\n"
            "    o[0] = lane;\n"
            "}\n",
            encoding="utf-8",
        )
        shifted_findings = audit_path(tmp_path, target="cdna")
        assert len(shifted_findings) == len(baseline_findings)
        assert filter_against_baseline(shifted_findings, baseline_json, base_dir=tmp_path) == []

        # Introduce a new portability issue -> only new finding remains
        kfile.write_text(
            "\n\n\n\n\n"
            "__global__ void r(int* o) {\n"
            "    int lane = threadIdx.x & 31;\n"
            "    unsigned m = __ballot_sync(0xFFFFFFFF, lane > 0);\n"
            "    o[0] = lane + (int)m;\n"
            "}\n",
            encoding="utf-8",
        )
        new_findings = audit_path(tmp_path, target="cdna")
        remaining = filter_against_baseline(new_findings, baseline_json, base_dir=tmp_path)
        assert remaining
        assert any(f.rule_id in ("CF-W64-002", "CF-W64-003") for f in remaining)
        assert all(f.line != 7 for f in remaining)


class TestPreReleaseAuditHardening:
    """Regression tests for SARIF path normalization, #elif guards, HIP_VERSION, and string literals."""

    def test_format_sarif_normalizes_windows_paths(self):
        finding = AuditFinding(
            rule_id="CF-W64-001",
            severity="error",
            file=r"C:\repo\src\kernel.cu",
            line=10,
            column=5,
            snippet="#define WARP_SIZE 32",
            message="Hardcoded warp size 32",
            suggestion="Use warpSize",
        )
        sarif = json.loads(format_sarif([finding]))
        uri = sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        assert uri == "C:/repo/src/kernel.cu"

    def test_elif_after_hip_guard_skips_non_hip_branch(self):
        src = (
            "#if defined(__HIP_PLATFORM_AMD__)\n"
            "int ok = 1;\n"
            "#elif defined(__CUDA_ARCH__)\n"
            "__global__ void cuda_only(int *o) { o[0] = __shfl_down_sync(0xFFFFFFFF, 1, 16); }\n"
            "#else\n"
            "int fallback = 0;\n"
            "#endif\n"
        )
        findings = audit_source(src, "elif_guard.cu", target="cdna")
        assert findings == []

    def test_hip_version_major_and_hip_version_suppress_cf_rocm_001(self):
        src = (
            "#if HIP_VERSION_MAJOR < 7\n"
            "constexpr int w1 = __AMDGCN_WAVEFRONT_SIZE;\n"
            "#endif\n"
            "#if HIP_VERSION < 70000000\n"
            "constexpr int w2 = __AMDGCN_WAVEFRONT_SIZE__;\n"
            "#endif\n"
            "#if HIP_VERSION_MAJOR >= 7\n"
            "constexpr int w3 = __AMDGCN_WAVEFRONT_SIZE;\n"
            "#endif\n"
        )
        findings = [f for f in audit_source(src, "hip_ver.cu", target="cdna") if f.rule_id == "CF-ROCM-001"]
        assert [f.line for f in findings] == [8]

    def test_arch_and_wmma_ignore_plain_string_literals_outside_asm(self):
        src = (
            'const char *msg1 = "Use cp.async.bulk or mma.sync for Hopper";\n'
            'const char *msg2 = "wgmma.mma_async example";\n'
            'const char *sym = "cuTensorMapEncodeTiled";\n'
            "__device__ void real_asm() {\n"
            '    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;");\n'
            '    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32");\n'
            "}\n"
        )
        findings = audit_source(src, "str_lit.cu", target="cdna")
        arch_lines = [f.line for f in findings if f.rule_id == "CF-ARCH-001"]
        wmma_lines = [f.line for f in findings if f.rule_id == "CF-WMMA-001"]
        # Line 1 & 2 plain strings are ignored; line 3 cuTensorMapEncodeTiled & line 5 asm cp.async are caught.
        assert 1 not in arch_lines
        assert 2 not in wmma_lines
        assert 3 in arch_lines
        assert 5 in arch_lines
        assert 6 in wmma_lines


