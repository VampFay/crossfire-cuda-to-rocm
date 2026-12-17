"""Comprehensive tests for the Wave64 & HIP migration static auditor."""
from __future__ import annotations

import json
import os
from pathlib import Path

from crossfire.analyzers.wave64_auditor import (
    AuditFinding,
    audit_path,
    audit_source,
    format_json,
    format_sarif,
    format_terminal,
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
        assert all(f.severity == "error" for f in findings)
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
        assert isinstance(driver["rules"], list) and len(driver["rules"]) >= 9
        rule_ids = {r["id"] for r in driver["rules"]}
        assert {
            "CF-W64-001",
            "CF-W64-002",
            "CF-W64-003",
            "CF-W64-004",
            "CF-ATTR-001",
            "CF-PTX-001",
            "CF-WMMA-001",
            "CF-CG-001",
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
