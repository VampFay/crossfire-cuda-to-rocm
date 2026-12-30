"""Regression tests for v1.0.1 #if guard parsing, README wording, and CLI exit codes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from crossfire.analyzers.wave64 import audit_source
from crossfire.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


# ============================================================
# 1. Numeric / compound #if guards (llama.cpp / CUDA-only blocks)
# ============================================================


@pytest.mark.parametrize(
    "label,guard_open",
    [
        ("cuda_arch_ge_num", "#if __CUDA_ARCH__ >= 700"),
        ("cuda_arch_ge_macro", "#if __CUDA_ARCH__ >= GGML_CUDA_CC_TURING"),
        ("defined_cuda_arch_and_lt", "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700"),
        ("cudart_version_ge", "#if CUDART_VERSION >= 11000"),
        ("defined_cudart_and_ge", "#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000"),
        ("ifdef_turing_mma", "#ifdef TURING_MMA_AVAILABLE"),
        ("if_defined_new_mma", "#if defined(NEW_MMA_AVAILABLE)"),
        ("ifdef_cp_async", "#ifdef CP_ASYNC_AVAILABLE"),
        ("compound_hip_and_cuda_arch", "#if defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 700"),
    ],
)
def test_cuda_only_guards_excluded_on_hip(label: str, guard_open: str) -> None:
    """CUDA-only #if blocks (numeric __CUDA_ARCH__, CUDART_VERSION, *_MMA_AVAILABLE) must not fire."""
    src = (
        f"{guard_open}\n"
        "__device__ unsigned int f(int p) {\n"
        "    return __ballot_sync(0xFFFFFFFF, p);\n"
        "}\n"
        "#endif\n"
    )
    findings = audit_source(src, f"{label}.cu", target="cdna")
    assert findings == [], f"{label} leaked findings inside CUDA-only guard: {findings}"


def test_live_hip_and_amd_guards_still_audited() -> None:
    """AMD/HIP-active branches must remain live and report Wave64 hazards."""
    amd_mfma = (
        "#ifdef AMD_MFMA_AVAILABLE\n"
        "__device__ unsigned int f(int p) {\n"
        "    return __ballot_sync(0xFFFFFFFF, p);\n"
        "}\n"
        "#endif\n"
    )
    assert any(f.rule_id == "CF-W64-002" for f in audit_source(amd_mfma, "amd.cu", target="cdna"))

    or_hip = (
        "#if defined(GGML_USE_HIP) || __CUDA_ARCH__ >= 700\n"
        "__device__ unsigned int f(int p) {\n"
        "    return __ballot_sync(0xFFFFFFFF, p);\n"
        "}\n"
        "#endif\n"
    )
    assert any(f.rule_id == "CF-W64-002" for f in audit_source(or_hip, "or_hip.cu", target="cdna"))

    lt_cuda = (
        "#if __CUDA_ARCH__ < 700\n"
        "__device__ unsigned int live_on_hip(int p) {\n"
        "    return __ballot_sync(0xFFFFFFFF, p);\n"
        "}\n"
        "#else\n"
        "__device__ unsigned int cuda_only_else(int p) {\n"
        "    return __ballot_sync(0xFFFFFFFF, p);\n"
        "}\n"
        "#endif\n"
    )
    lt_findings = [
        f for f in audit_source(lt_cuda, "lt_cuda.cu", target="cdna") if f.rule_id == "CF-W64-002"
    ]
    assert len(lt_findings) == 1
    assert lt_findings[0].line == 3


# ============================================================
# 2. README benchmark wording qualification
# ============================================================


def test_readme_benchmark_wording_is_qualified() -> None:
    """README must label refreshed OSS count as static findings and 50/50 as in-sample post-fix precision."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "1,080 static findings" in readme
    assert "1,153 AMD CDNA / Wave64 hazards" not in readme
    assert "Synthetic Rule-Regression Corpus" in readme
    assert "72.0%" not in readme
    assert "50/50" not in readme
    assert "CI-Ready" not in readme


# ============================================================
# 3. CLI exit-code fixes (port missing key -> 2, verify no Docker -> 3)
# ============================================================


def test_cli_port_missing_api_key_exits_2_without_rag_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """crossfire port --no-sandbox with missing provider key exits 2 without calling RAG."""
    cu = tmp_path / "k.cu"
    cu.write_text("__global__ void k() {}\n", encoding="utf-8")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    rag_called = False

    def fail_if_rag_called(_src: str) -> str:
        nonlocal rag_called
        rag_called = True
        return ""

    monkeypatch.setattr("crossfire.cli._retrieve_rag_context", fail_if_rag_called)
    rc = cli_main(["port", str(cu), "--no-sandbox", "--provider", "anthropic"])
    captured = capsys.readouterr()

    assert rc == 2
    assert rag_called is False
    assert "Configuration error" in captured.err


def test_cli_verify_missing_docker_exits_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """crossfire verify exits 3 when Docker/ROCm sandbox is unavailable."""
    hip = tmp_path / "k.hip"
    hip.write_text("#include <hip/hip_runtime.h>\nint main() { return 0; }\n", encoding="utf-8")

    unavailable_payload = {
        "file": str(hip),
        "arch": "gfx942",
        "success": False,
        "compile_success": False,
        "execution_success": False,
        "baseline_available": False,
        "baseline_source": None,
        "differentially_verified": False,
        "verification_level": "failed",
        "verification_summary": "Verification failed during hipcc compilation.",
        "compile": {
            "success": False,
            "errors": "Docker is not installed or daemon is not running.",
        },
        "run": None,
        "diff": None,
    }

    async def fake_run_verify(*_args, **_kwargs):
        return unavailable_payload, False

    with patch("crossfire.cli._run_verify", side_effect=fake_run_verify):
        rc = cli_main(["verify", str(hip)])

    capsys.readouterr()
    assert rc == 3
