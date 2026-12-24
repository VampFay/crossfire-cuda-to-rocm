"""Regression tests for closing the 3 Wave64 audit misses (CF-W64-001/003/004)."""

from __future__ import annotations

import pytest

from crossfire.analyzers.wave64 import audit_source

# ============================================================
# 1. CF-W64-003: Signed int / int32_t on __ballot* / __activemask
# ============================================================


@pytest.mark.parametrize(
    "label,body",
    [
        ("signed_int_activemask", "int m = __activemask();"),
        ("int32_ballot_sync", "int32_t m = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, pred);"),
        ("std_int32_ballot", "std::int32_t m = __ballot(pred);"),
        ("signed_int_ballot", "signed int m = __ballot(pred);"),
        ("signed_cast_activemask", "uint64_t m = (int)__activemask();"),
        ("static_cast_int32", "uint64_t m = static_cast<int32_t>(__activemask());"),
        ("reassigned_signed_int", "int m;\n    m = __activemask();"),
    ],
)
def test_cf_w64_003_catches_signed_32bit_ballot_and_activemask(label: str, body: str) -> None:
    """Signed int / int32_t storing __ballot* / __activemask must fire CF-W64-003."""
    src = f"__global__ void k(int pred) {{\n    {body}\n}}\n"
    findings = [f for f in audit_source(src, f"{label}.cu") if f.rule_id == "CF-W64-003"]
    assert findings, f"{label} missed CF-W64-003"


@pytest.mark.parametrize(
    "label,body",
    [
        ("uint64_activemask", "uint64_t m = __activemask();"),
        ("ull_activemask", "unsigned long long m = __activemask();"),
        ("long_int_activemask", "long int m = __activemask();"),
        ("auto_activemask", "auto m = __activemask();"),
    ],
)
def test_cf_w64_003_allows_64bit_and_auto_types(label: str, body: str) -> None:
    """64-bit integer types and auto must not trigger CF-W64-003."""
    src = f"__global__ void k(int pred) {{\n    {body}\n}}\n"
    findings = [f for f in audit_source(src, f"{label}.cu") if f.rule_id == "CF-W64-003"]
    assert not findings, f"{label} falsely triggered CF-W64-003: {findings}"


# ============================================================
# 2. CF-W64-004: < 32 / <= 16 / <= 31 warp-shuffle loops
# ============================================================


@pytest.mark.parametrize(
    "label,loop",
    [
        (
            "doubling_lt32_shfl_up",
            ("for (int offset = 1; offset < 32; offset <<= 1) {\n"
            "        val += __shfl_up_sync(0xFFFFFFFFFFFFFFFFULL, val, offset);\n"
            "    }"),
        ),
        (
            "mul2_lt32_shfl_xor",
            ("for (int s = 1; s < 32; s *= 2) {\n"
            "        val += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, val, s);\n"
            "    }"),
        ),
        (
            "lane_iter_lt32_shfl",
            ("for (int i = 0; i < 32; i++) {\n"
            "        val += __shfl_sync(0xFFFFFFFFFFFFFFFFULL, val, i);\n"
            "    }"),
        ),
        (
            "doubling_le16_shfl_down",
            ("for (int offset = 1; offset <= 16; offset <<= 1) {\n"
            "        val += __shfl_down(val, offset);\n"
            "    }"),
        ),
        (
            "lane_iter_le31_shfl",
            ("for (int lane = 0; lane <= 31; ++lane) {\n"
            "        val += __shfl(val, lane);\n"
            "    }"),
        ),
    ],
)
def test_cf_w64_004_catches_lt32_shuffle_loops(label: str, loop: str) -> None:
    """Warp-shuffle loops with hardcoded < 32 / <= 16 / <= 31 bounds must fire CF-W64-004."""
    src = f"__global__ void k(float* out) {{\n    float val = out[threadIdx.x];\n    {loop}\n    out[threadIdx.x] = val;\n}}\n"
    findings = [f for f in audit_source(src, f"{label}.cu") if f.rule_id == "CF-W64-004"]
    assert findings, f"{label} missed CF-W64-004"


def test_cf_w64_004_ignores_non_shuffle_lt32_and_warpsize_loops() -> None:
    """Loops without __shfl* or loops bounded by warpSize must not trigger CF-W64-004."""
    src = (
        "__global__ void ok(float* a, float* b) {\n"
        "    float val = a[threadIdx.x];\n"
        "    for (int i = 0; i < 32; i++) {\n"
        "        b[i] = a[i];\n"
        "    }\n"
        "    for (int offset = 1; offset < warpSize; offset <<= 1) {\n"
        "        val += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, val, offset);\n"
        "    }\n"
        "    b[threadIdx.x] = val;\n"
        "}\n"
    )
    findings = [f for f in audit_source(src, "ok_loops.cu") if f.rule_id == "CF-W64-004"]
    assert not findings, f"False CF-W64-004 on safe loops: {findings}"


# ============================================================
# 3. CF-W64-001: kLanes / LANES / WARP_LANES constants
# ============================================================


@pytest.mark.parametrize(
    "label,decl",
    [
        ("constexpr_kLanes", "constexpr int kLanes = 32;"),
        ("const_LANES", "const int LANES = 32;"),
        ("static_constexpr_kWarpLanes", "static constexpr uint32_t kWarpLanes = 32;"),
        ("constexpr_kNumLanes", "constexpr int kNumLanes = 32;"),
        ("define_LANES", "#define LANES 32"),
        ("define_WARP_LANES", "#define WARP_LANES 32"),
        ("define_WAVE_SIZE", "#define WAVE_SIZE 32"),
    ],
)
def test_cf_w64_001_catches_lanes_and_wave_constants(label: str, decl: str) -> None:
    """Hardcoded kLanes / LANES / WARP_LANES / WAVE_SIZE = 32 constants must fire CF-W64-001."""
    src = f"{decl}\n__global__ void k() {{}}\n"
    findings = [f for f in audit_source(src, f"{label}.cu") if f.rule_id == "CF-W64-001"]
    assert findings, f"{label} missed CF-W64-001"


def test_cf_w64_001_allows_wave64_lanes_constant() -> None:
    """Constants set to 64 or warpSize must not trigger CF-W64-001."""
    src = (
        "constexpr int kLanes = 64;\n"
        "#define LANES 64\n"
        "__global__ void k() { int lanes = warpSize; }\n"
    )
    findings = [f for f in audit_source(src, "ok_lanes.cu") if f.rule_id == "CF-W64-001"]
    assert not findings, f"False CF-W64-001 on 64/warpSize: {findings}"
