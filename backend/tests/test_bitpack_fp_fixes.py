"""Regression tests for CF-W64-001 / CF-W64-006 32-bit bit-packing FP fixes and advice."""

from __future__ import annotations

import pytest

from crossfire.analyzers.wave64 import audit_source
from crossfire.analyzers.wave64.rules import _RULE_CATALOG


@pytest.mark.parametrize(
    "label,body",
    [
        ("or_div32_mod32", "out[tid / 32] |= 1u << (tid % 32);"),
        ("or_shr5_and31", "out[tid >> 5] |= (1U << (tid & 31));"),
        ("and_not_div32_mod32", "out[tid / 32] &= ~(1u << (tid % 32));"),
        ("xor_shr5_hex1f", "out[tid >> 5] ^= 1u << (tid & 0x1f);"),
        ("atomic_or_bitpack", "atomicOr(&out[tid / 32], 1u << (tid % 32));"),
        ("atomic_and_bitpack", "atomicAnd(&out[tid >> 5], ~(1u << (tid & 31)));"),
        ("bit_extract_div32_mod32", "int b = (out[tid / 32] >> (tid % 32)) & 1; out[0] = b;"),
        ("bit_test_and_shift", "if (out[tid / 32] & (1u << (tid % 32))) out[0] = 1;"),
        (
            "two_line_bitpack",
            "uint32_t bit = 1u << (tid % 32);\n    out[tid / 32] |= bit;",
        ),
        (
            "nested_paren_bounded_shift",
            "uint32_t m = 1u << ((tid + offset) % 32);\n    out[tid / 32] |= m;",
        ),
    ],
)
def test_bitpacking_32bit_idioms_not_flagged(label: str, body: str) -> None:
    """Valid 32-bit bit-packing / bitset idioms must not trigger CF-W64-001 or CF-W64-006."""
    src = (
        "__global__ void bitpack_kernel(unsigned int* out, int offset) {\n"
        "    int tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
        f"    {body}\n"
        "}\n"
    )
    findings = audit_source(src, f"{label}.cu")
    rule_ids = [f.rule_id for f in findings]
    assert "CF-W64-001" not in rule_ids, f"{label} falsely triggered CF-W64-001: {findings}"
    assert "CF-W64-006" not in rule_ids, f"{label} falsely triggered CF-W64-006: {findings}"


@pytest.mark.parametrize(
    "label,body,expected_rule",
    [
        ("lane_and31", "int lane = threadIdx.x & 31;", "CF-W64-001"),
        ("lane_mod32", "int lane = threadIdx.x % 32;", "CF-W64-001"),
        ("warp_shr5", "int warp = tid >> 5;", "CF-W64-001"),
        ("shared_warp_div32", "__shared__ float sdata[64];\n    sdata[tid / 32] = val;", "CF-W64-001"),
        ("unbounded_lane_shift", "uint32_t m = 1u << lane;", "CF-W64-006"),
        ("warpsize_mod_shift", "uint32_t m = 1u << (threadIdx.x % warpSize);", "CF-W64-006"),
        ("shifted_plus_one", "uint32_t m = 1u << ((tid % 32) + 1);", "CF-W64-006"),
        ("precedence_add_mod32", "uint32_t m = 1u << (lane + tid % 32);", "CF-W64-006"),
    ],
)
def test_real_wave64_hazards_still_flagged(label: str, body: str, expected_rule: str) -> None:
    """Real Wave64 warp/lane hazards and unbounded 32-bit shifts must still fire."""
    src = (
        "__global__ void wave64_hazard(float val, int lane) {\n"
        "    int tid = threadIdx.x;\n"
        f"    {body}\n"
        "}\n"
    )
    findings = audit_source(src, f"{label}.cu")
    rule_ids = {f.rule_id for f in findings}
    assert expected_rule in rule_ids, f"{label} missed {expected_rule}: {findings}"


def test_w64_001_suggestions_qualify_bitpacking_exception() -> None:
    """CF-W64-001 advice must not tell users to blindly replace 32 in 32-bit bit-packing math."""
    assert "bitset" in _RULE_CATALOG["CF-W64-001"]["help"].lower()
    assert "bitset" in _RULE_CATALOG["CF-W64-006"]["help"].lower()

    src = (
        "__global__ void k() {\n"
        "    int tid = threadIdx.x;\n"
        "    int a = tid & 31;\n"
        "    int b = tid % 32;\n"
        "    int c = tid >> 5;\n"
        "    int d = tid / 32;\n"
        "}\n"
    )
    findings = [f for f in audit_source(src, "advice.cu") if f.rule_id == "CF-W64-001"]
    assert len(findings) == 4
    for finding in findings:
        sug = finding.suggestion.lower()
        assert "warpsize" in sug
        assert "bitset" in sug or "bit-packing" in sug
