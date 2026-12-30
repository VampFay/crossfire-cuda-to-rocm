"""Regression tests for v1.0.1 architectural hardening:
1. Three-valued C preprocessor #if expression evaluator (fail-open on Unknown).
2. Usage-based = 32 constant detection (with tile-size & bit-packing negative tests).
3. while / do-while warp-shuffle loops (CF-W64-004).
4. Unverified static_advisories surfaced in TranslationResult and CLI port output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from crossfire.agents.nodes import _run_post_translate_static_check
from crossfire.analyzers.wave64 import audit_source
from crossfire.analyzers.wave64.masking import _eval_pp_expr
from crossfire.cli import main as cli_main
from crossfire.models.base import ModelResponse
from crossfire.schemas import JobStatus, TranslationResult

# ============================================================
# 1. Three-valued C preprocessor #if evaluator
# ============================================================


@pytest.mark.parametrize(
    "label,guard_open",
    [
        ("ne_610", "#if __CUDA_ARCH__ != 610"),
        ("not_ge_700", "#if !(__CUDA_ARCH__ >= 700)"),
        ("ge_700_or_not_foo", "#if __CUDA_ARCH__ >= 700 || !defined(FOO)"),
        ("unknown_foo", "#if defined(FOO)"),
    ],
)
def test_live_or_unknown_pp_guards_keep_ptx_live(label: str, guard_open: str) -> None:
    """Branches evaluating to True or Unknown on HIP must stay live (fail-open)."""
    src = (
        f"{guard_open}\n"
        '__device__ void f() { asm volatile("mov.u32 %0, %%laneid;" : "=r"(x)); }\n'
        "#endif\n"
    )
    findings = audit_source(src, f"{label}.cu", target="cdna")
    assert any(f.rule_id == "CF-PTX-001" for f in findings), (
        f"{label} skipped live/unknown HIP branch: {findings}"
    )


def test_three_valued_pp_expr_truth_table() -> None:
    """Verify Kleene 3-valued logic and C preprocessor semantics on HIP."""
    assert _eval_pp_expr("__CUDA_ARCH__ != 610", target="cdna") is True
    assert _eval_pp_expr("!(__CUDA_ARCH__ >= 700)", target="cdna") is True
    assert _eval_pp_expr("__CUDA_ARCH__ >= 700 || !defined(FOO)", target="cdna") is None
    assert _eval_pp_expr("__CUDA_ARCH__ >= 700 && defined(FOO)", target="cdna") is False
    assert _eval_pp_expr("!defined(GGML_USE_HIP) && defined(FOO)", target="cdna") is False
    assert _eval_pp_expr("defined(GGML_USE_HIP) || defined(FOO)", target="cdna") is True
    assert _eval_pp_expr("__AMDGCN_WAVEFRONT_SIZE == 64", target="cdna") is False
    assert _eval_pp_expr("__AMDGCN_WAVEFRONT_SIZE == 32", target="cdna") is False
    assert _eval_pp_expr("__AMDGCN_WAVEFRONT_SIZE == 32", target="rdna") is False
    assert _eval_pp_expr("__CUDA_ARCH__ >= MY_CC", target="cdna", file_defines={"MY_CC": 750}) is False


def test_unknown_if_else_keeps_both_branches_live() -> None:
    """When `#if defined(FOO)` is Unknown, both `#if` and `#else` stay live."""
    src = (
        "#if defined(FOO)\n"
        "__device__ unsigned int a(int p) { return __ballot_sync(0xFFFFFFFF, p); }\n"
        "#else\n"
        "__device__ unsigned int b(int p) { return __ballot_sync(0xFFFFFFFF, p); }\n"
        "#endif\n"
    )
    w64_002 = [f for f in audit_source(src, "unk.cu", target="cdna") if f.rule_id == "CF-W64-002"]
    assert len(w64_002) == 2


def test_definite_true_if_masks_elif_and_else() -> None:
    """Once `#if defined(__HIP_PLATFORM_AMD__)` is True, `#elif` and `#else` are dead."""
    src = (
        "#if defined(__HIP_PLATFORM_AMD__)\n"
        "__device__ void hip_ok() {}\n"
        "#elif defined(FOO)\n"
        '__device__ void dead_elif() { asm volatile("mov.u32 %0, %%laneid;"); }\n'
        "#else\n"
        '__device__ void dead_else() { asm volatile("mov.u32 %0, %%laneid;"); }\n'
        "#endif\n"
    )
    assert audit_source(src, "hip_true.cu", target="cdna") == []


# ============================================================
# 2. Usage-based = 32 constant detection + negative tile tests
# ============================================================


def test_usage_based_const32_catches_arbitrary_names() -> None:
    """`kSimd = 32`, `const int W = 32`, and `#define N 32` used in warp/lane math fire CF-W64-001."""
    src_simd = (
        "constexpr int kSimd = 32;\n"
        "__global__ void k(int *out) {\n"
        "    int lane = threadIdx.x % kSimd;\n"
        "    out[threadIdx.x] = lane;\n"
        "}\n"
    )
    assert any(f.rule_id == "CF-W64-001" for f in audit_source(src_simd, "simd.cu", target="cdna"))

    src_w = (
        "const int W = 32;\n"
        "__global__ void k(int *out) {\n"
        "    int wid = threadIdx.x / W;\n"
        "    out[threadIdx.x] = wid;\n"
        "}\n"
    )
    assert any(f.rule_id == "CF-W64-001" for f in audit_source(src_w, "w.cu", target="cdna"))

    src_macro_shfl = (
        "#define N 32\n"
        "__device__ float r(float v) {\n"
        "    for (int d = 1; d < N; d <<= 1) { v += __shfl_xor_sync(~0ULL, v, d); }\n"
        "    return v;\n"
        "}\n"
    )
    assert any(
        f.rule_id == "CF-W64-001" for f in audit_source(src_macro_shfl, "macro.cu", target="cdna")
    )


def test_tile_size_and_bitpack_const32_do_not_false_positive() -> None:
    """Matrix tile sizes and 32-bit word bit-packing constants equal to 32 must NOT fire."""
    tile_src = (
        "constexpr int TILE = 32;\n"
        "__global__ void matmul(const float *A, const float *B, float *C, int N) {\n"
        "    __shared__ float sA[TILE][TILE];\n"
        "    __shared__ float sB[TILE][TILE];\n"
        "    int row = blockIdx.y * TILE + threadIdx.y;\n"
        "    int col = blockIdx.x * TILE + threadIdx.x;\n"
        "    float acc = 0.0f;\n"
        "    for (int t = 0; t < TILE; ++t) { acc += sA[threadIdx.y][t] * sB[t][threadIdx.x]; }\n"
        "    C[row * N + col] = acc;\n"
        "}\n"
    )
    assert audit_source(tile_src, "tile.cu", target="cdna") == []

    bitpack_src = (
        "constexpr int BITS = 32;\n"
        "__global__ void mark(unsigned int *bits) {\n"
        "    int tid = threadIdx.x;\n"
        "    bits[tid / BITS] |= 1u << (tid % BITS);\n"
        "}\n"
    )
    assert audit_source(bitpack_src, "bitpack.cu", target="cdna") == []


# ============================================================
# 3. while / do-while warp-shuffle loops (CF-W64-004)
# ============================================================


def test_while_and_do_while_shuffle_loops_caught() -> None:
    """`while (d < 32)` and `do { ... } while (d < 32)` shuffle loops fire CF-W64-004."""
    while_src = (
        "__device__ float reduce(float v) {\n"
        "    int d = 1;\n"
        "    while (d < 32) {\n"
        "        v += __shfl_down_sync(~0ULL, v, d);\n"
        "        d <<= 1;\n"
        "    }\n"
        "    return v;\n"
        "}\n"
    )
    assert any(f.rule_id == "CF-W64-004" for f in audit_source(while_src, "w.cu", target="cdna"))

    do_while_src = (
        "__device__ float reduce_do(float v) {\n"
        "    int d = 1;\n"
        "    do {\n"
        "        v += __shfl_xor_sync(~0ULL, v, d);\n"
        "        d <<= 1;\n"
        "    } while (d < 32);\n"
        "    return v;\n"
        "}\n"
    )
    assert any(f.rule_id == "CF-W64-004" for f in audit_source(do_while_src, "dw.cu", target="cdna"))

    safe_while = (
        "__device__ float reduce_ok(float v) {\n"
        "    int d = 1;\n"
        "    while (d < warpSize) {\n"
        "        v += __shfl_down_sync(~0ULL, v, d);\n"
        "        d <<= 1;\n"
        "    }\n"
        "    return v;\n"
        "}\n"
    )
    assert audit_source(safe_while, "ok.cu", target="cdna") == []


# ============================================================
# 4. Unverified static_advisories surfaced in result & CLI
# ============================================================


def test_static_advisories_marked_unverified_in_result_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Translated code with Wave64 findings surfaces unverified advisories in result & CLI."""
    buggy_hip = (
        "#include <hip/hip_runtime.h>\n"
        "__device__ unsigned int f(int p) { return __ballot_sync(0xFFFFFFFF, p); }\n"
    )
    _txt, advisories = _run_post_translate_static_check(buggy_hip, "k.hip")
    assert advisories
    assert all(a.get("unverified") is True for a in advisories)
    assert any(a.get("rule_id") == "CF-W64-002" for a in advisories)

    res = TranslationResult(
        job_id="job-adv-1",
        status=JobStatus.DONE,
        cuda_source="__global__ void k() {}",
        translated_code=buggy_hip,
        static_advisories=advisories,
    )
    dumped = res.model_dump(mode="json")
    assert dumped["static_advisories"][0]["unverified"] is True

    cu = tmp_path / "k.cu"
    cu.write_text("__global__ void k() {}\n", encoding="utf-8")
    out_hip = tmp_path / "k.hip"

    class FakeClient:
        async def translate(self, _src, rag_context="", error_feedback=None):
            return ModelResponse(
                code=buggy_hip,
                tokens_used=10,
                cost_usd=0.0,
                used_stub=False,
                model_name="fake",
            )

    class FakeRegistry:
        def get_client(self, provider="auto"):
            return FakeClient()

    monkeypatch.setitem(
        sys.modules,
        "crossfire.models.registry",
        SimpleNamespace(ProviderRegistry=FakeRegistry),
    )
    rc = cli_main(["port", str(cu), "--no-sandbox", "--provider", "anthropic", "--output", str(out_hip)])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert payload["static_advisories"]
    assert payload["static_advisories"][0]["unverified"] is True
    assert "[unverified]" in captured.err
