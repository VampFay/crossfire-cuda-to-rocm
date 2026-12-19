"""Tests for the Crossfire CLI (``app.cli``) and entrypoint registration."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from crossfire import __version__
from crossfire.cli import main
from crossfire.models.base import ModelResponse
from crossfire.schemas import CompileResult, DiffResult, RunResult

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLE_REDUCE = REPO_ROOT / "samples" / "cuda" / "06_custom_reduce.cu"
SAMPLE_VECTOR_ADD = REPO_ROOT / "samples" / "cuda" / "01_vector_add.cu"

try:
    import crossfire.analyzers.wave64_auditor  # noqa: F401

    HAS_WAVE64_AUDITOR = True
except ImportError:
    HAS_WAVE64_AUDITOR = False


CLEAN_CUDA_SOURCE = """\
#include <cuda_runtime.h>

__global__ void scale_array(float* out, const float* in, float alpha, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = alpha * in[idx];
    }
}
"""


def test_pyproject_registers_crossfire_script():
    """pyproject.toml registers crossfire = crossfire.cli:main under [project.scripts]."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["crossfire"] == "crossfire.cli:main"


def test_cli_version_flag(capsys):
    """crossfire --version prints crossfire-rocm <version> and exits 0."""
    rc = main(["--version"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out.strip() == f"crossfire-rocm {__version__}"


def test_cli_version_subprocess():
    """python -m app.cli --version prints crossfire-rocm <version> cleanly."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "backend")
    proc = subprocess.run(
        [sys.executable, "-m", "crossfire.cli", "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == f"crossfire-rocm {__version__}"


def test_cli_audit_missing_path_returns_nonzero(capsys):
    """crossfire audit on a nonexistent path exits non-zero when auditor is present."""
    if not HAS_WAVE64_AUDITOR:
        pytest.skip("wave64_auditor module not yet merged")
    rc = main(["audit", str(REPO_ROOT / "does_not_exist_12345.cu")])
    captured = capsys.readouterr()
    assert rc != 0
    assert "not found" in captured.err.lower()


@pytest.mark.skipif(not HAS_WAVE64_AUDITOR, reason="wave64_auditor module not yet merged")
def test_cli_audit_json_format(capsys):
    """crossfire audit samples/cuda/06_custom_reduce.cu --format json emits valid JSON findings."""
    rc = main(["audit", str(SAMPLE_REDUCE), "--format", "json", "--fail-on", "none"])
    captured = capsys.readouterr()
    assert rc == 0
    data = json.loads(captured.out)
    findings = data["findings"] if isinstance(data, dict) and "findings" in data else data
    assert isinstance(findings, list)
    assert len(findings) >= 1


@pytest.mark.skipif(not HAS_WAVE64_AUDITOR, reason="wave64_auditor module not yet merged")
def test_cli_audit_sarif_format(capsys):
    """crossfire audit samples/cuda/06_custom_reduce.cu --format sarif emits valid SARIF 2.1.0."""
    rc = main(["audit", str(SAMPLE_REDUCE), "--format", "sarif", "--fail-on", "none"])
    captured = capsys.readouterr()
    assert rc == 0
    sarif = json.loads(captured.out)
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"]) >= 1
    assert len(sarif["runs"][0]["results"]) >= 1


@pytest.mark.skipif(not HAS_WAVE64_AUDITOR, reason="wave64_auditor module not yet merged")
def test_cli_audit_fail_on_error_exits_nonzero():
    """crossfire audit samples/cuda/06_custom_reduce.cu --fail-on error returns non-zero."""
    rc = main(["audit", str(SAMPLE_REDUCE), "--fail-on", "error"])
    assert rc != 0


@pytest.mark.skipif(not HAS_WAVE64_AUDITOR, reason="wave64_auditor module not yet merged")
def test_cli_audit_clean_file_exits_zero(tmp_path):
    """crossfire audit on a clean CUDA kernel exits 0 under --fail-on error."""
    clean_file = tmp_path / "clean_kernel.cu"
    clean_file.write_text(CLEAN_CUDA_SOURCE, encoding="utf-8")
    rc = main(["audit", str(clean_file), "--fail-on", "error"])
    assert rc == 0


@pytest.mark.skipif(not HAS_WAVE64_AUDITOR, reason="wave64_auditor module not yet merged")
def test_cli_audit_output_file(tmp_path):
    """crossfire audit --output writes report to disk."""
    out_file = tmp_path / "audit.json"
    rc = main(
        [
            "audit",
            str(SAMPLE_REDUCE),
            "--format",
            "json",
            "--output",
            str(out_file),
            "--fail-on",
            "none",
        ]
    )
    assert rc == 0
    assert out_file.is_file()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    findings = data["findings"] if isinstance(data, dict) and "findings" in data else data
    assert len(findings) >= 1


@pytest.mark.skipif(not HAS_WAVE64_AUDITOR, reason="wave64_auditor module not yet merged")
def test_cli_audit_target_cdna_vs_rdna_and_ignore(tmp_path):
    """crossfire audit --target cdna|rdna and --ignore filter findings and exit codes."""
    cu_file = tmp_path / "tex.cu"
    cu_file.write_text(
        "__global__ void k(cudaTextureObject_t t, float *o) {\n"
        "    o[0] = tex2D<float>(t, 0.5f, 0.5f);\n"
        "}\n",
        encoding="utf-8",
    )
    cdna_out = tmp_path / "cdna.json"
    rc_cdna = main(
        [
            "audit",
            str(cu_file),
            "--target",
            "cdna",
            "--format",
            "json",
            "--output",
            str(cdna_out),
            "--fail-on",
            "error",
        ]
    )
    assert rc_cdna == 1
    cdna_data = json.loads(cdna_out.read_text(encoding="utf-8"))
    assert any(f["rule_id"] == "CF-CDNA-001" and f["severity"] == "error" for f in cdna_data["findings"])

    rdna_out = tmp_path / "rdna.json"
    rc_rdna = main(
        [
            "audit",
            str(cu_file),
            "--target",
            "rdna",
            "--format",
            "json",
            "--output",
            str(rdna_out),
            "--fail-on",
            "error",
        ]
    )
    assert rc_rdna == 0
    rdna_data = json.loads(rdna_out.read_text(encoding="utf-8"))
    assert rdna_data["findings"] == []

    rc_ignored = main(
        [
            "audit",
            str(cu_file),
            "--target",
            "cdna",
            "--ignore",
            "CF-CDNA-001",
            "--fail-on",
            "error",
        ]
    )
    assert rc_ignored == 0


def test_cli_port_no_sandbox_auto_writes_hip(tmp_path, capsys):
    """crossfire port --no-sandbox translates sample CUDA to a .hip file."""
    out_hip = tmp_path / "vector_add.hip"
    rc = main(
        [
            "port",
            str(SAMPLE_VECTOR_ADD),
            "--provider",
            "auto",
            "--no-sandbox",
            "--output",
            str(out_hip),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert out_hip.is_file()
    hip_text = out_hip.read_text(encoding="utf-8")
    assert "hip" in hip_text.lower()
    summary = json.loads(captured.out)
    assert summary["output"] == str(out_hip)


def test_cli_port_with_provider_registry(tmp_path, monkeypatch, capsys):
    """crossfire port --provider <name> --no-sandbox delegates to ProviderRegistry."""

    class FakeClient:
        async def translate(self, cuda_source, rag_context="", error_feedback=None):
            return ModelResponse(
                code="#include <hip/hip_runtime.h>\n// fake ported\n",
                tokens_used=42,
                cost_usd=0.001,
                used_stub=False,
                model_name="claude-sonnet-test",
            )

    class FakeRegistry:
        def get_client(self, provider="auto"):
            assert provider == "anthropic"
            return FakeClient()

    monkeypatch.setitem(
        sys.modules,
        "crossfire.models.registry",
        SimpleNamespace(ProviderRegistry=FakeRegistry),
    )

    out_hip = tmp_path / "ported.hip"
    rc = main(
        [
            "port",
            str(SAMPLE_VECTOR_ADD),
            "--provider",
            "anthropic",
            "--no-sandbox",
            "--output",
            str(out_hip),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "fake ported" in out_hip.read_text(encoding="utf-8")
    summary = json.loads(captured.out)
    assert summary["provider"] == "anthropic"
    assert summary["tokens_used"] == 42


def test_cli_verify_success_and_failure(tmp_path, monkeypatch, capsys):
    """crossfire verify exits 0 when compile/run/diff pass and 1 on failure."""
    hip_file = tmp_path / "kernel.hip"
    hip_file.write_text("#include <hip/hip_runtime.h>\nint main() { return 0; }\n", encoding="utf-8")
    baseline_file = tmp_path / "baseline.json"
    baseline_file.write_text(json.dumps({"sum": 10.0}), encoding="utf-8")

    class PassingSandbox:
        def is_available(self):
            return True

        def is_direct_mode(self):
            return False

        async def compile(self, hip_source, filename="translated.hip"):
            return CompileResult(success=True, binary_path=str(tmp_path / "bin"), compile_time_ms=10)

        async def run(self, binary_path, inputs, timeout=None):
            return RunResult(success=True, outputs={"sum": 10.0}, runtime_ms=5, exit_code=0)

        def diff(self, actual, baseline, threshold=1e-5, baseline_source="analytical"):
            return DiffResult(success=True, max_abs_error=0.0, mse=0.0, threshold=threshold)

        def _cleanup_files(self, *paths):
            pass

    monkeypatch.setattr("crossfire.sandbox.compiler.SandboxClient", PassingSandbox)
    rc = main(["verify", str(hip_file), "--baseline", str(baseline_file), "--arch", "gfx942"])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert payload["success"] is True
    assert payload["compile_success"] is True
    assert payload["execution_success"] is True
    assert payload["baseline_available"] is True
    assert payload["baseline_source"] == "user_baseline"
    assert payload["differentially_verified"] is True
    assert payload["verification_level"] == "differentially_verified"
    assert "differentially verified" in captured.err.lower()
    assert payload["arch"] == "gfx942"

    # Running verify without any baseline reports executed (not differentially verified)
    rc_no_base = main(["verify", str(hip_file), "--arch", "gfx942"])
    cap_no_base = capsys.readouterr()
    assert rc_no_base == 0
    p_no_base = json.loads(cap_no_base.out)
    assert p_no_base["success"] is True
    assert p_no_base["compile_success"] is True
    assert p_no_base["execution_success"] is True
    assert p_no_base["baseline_available"] is False
    assert p_no_base["baseline_source"] is None
    assert p_no_base["differentially_verified"] is False
    assert p_no_base["verification_level"] == "executed"
    assert "without a baseline" in cap_no_base.err.lower()

    # Failing diff reports failed level even when compile + run succeeded
    class DiffFailingSandbox(PassingSandbox):
        def diff(self, actual, baseline, threshold=1e-5, baseline_source="analytical"):
            return DiffResult(success=False, max_abs_error=1.0, mse=1.0, threshold=threshold)

    monkeypatch.setattr("crossfire.sandbox.compiler.SandboxClient", DiffFailingSandbox)
    rc_diff_fail = main(["verify", str(hip_file), "--baseline", str(baseline_file)])
    cap_diff_fail = capsys.readouterr()
    assert rc_diff_fail == 1
    p_diff_fail = json.loads(cap_diff_fail.out)
    assert p_diff_fail["success"] is False
    assert p_diff_fail["compile_success"] is True
    assert p_diff_fail["execution_success"] is True
    assert p_diff_fail["baseline_available"] is True
    assert p_diff_fail["differentially_verified"] is False
    assert p_diff_fail["verification_level"] == "failed"

    class FailingSandbox(PassingSandbox):
        async def compile(self, hip_source, filename="translated.hip"):
            return CompileResult(success=False, errors="syntax error", compile_time_ms=5)

    monkeypatch.setattr("crossfire.sandbox.compiler.SandboxClient", FailingSandbox)
    rc_fail = main(["verify", str(hip_file), "--baseline", str(baseline_file)])
    cap_fail = capsys.readouterr()
    assert rc_fail == 1
    p_fail = json.loads(cap_fail.out)
    assert p_fail["compile_success"] is False
    assert p_fail["execution_success"] is False
    assert p_fail["differentially_verified"] is False
    assert p_fail["verification_level"] == "failed"


def test_cli_port_accepts_openrouter_provider(tmp_path, monkeypatch, capsys):
    """crossfire port accepts openrouter in PROVIDER_CHOICES and passes it to ProviderRegistry."""
    from crossfire.cli import PROVIDER_CHOICES

    assert "openrouter" in PROVIDER_CHOICES

    seen_providers: list[str] = []

    class FakeClient:
        async def translate(self, cuda_source, rag_context="", error_feedback=None):
            return ModelResponse(
                code="#include <hip/hip_runtime.h>\n// openrouter ported\n",
                tokens_used=12,
                cost_usd=0.0005,
                used_stub=False,
                model_name="anthropic/claude-sonnet-4-6",
            )

    class FakeRegistry:
        def get_client(self, provider="auto"):
            seen_providers.append(provider)
            return FakeClient()

    monkeypatch.setitem(
        sys.modules,
        "crossfire.models.registry",
        SimpleNamespace(ProviderRegistry=FakeRegistry),
    )

    out_hip = tmp_path / "openrouter.hip"
    rc = main(
        [
            "port",
            str(SAMPLE_VECTOR_ADD),
            "--provider",
            "openrouter",
            "--no-sandbox",
            "--output",
            str(out_hip),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert seen_providers == ["openrouter"]
    summary = json.loads(captured.out)
    assert summary["provider"] == "openrouter"


def test_cli_serve_invokes_uvicorn(monkeypatch):
    """crossfire serve launches uvicorn for app.main:app with host and port."""
    calls: list[tuple[str, str, int]] = []

    def fake_run(app_target: str, host: str, port: int):
        calls.append((app_target, host, port))

    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=fake_run))
    rc = main(["serve", "--host", "0.0.0.0", "--port", "9100"])
    assert rc == 0
    assert calls == [("crossfire.main:app", "0.0.0.0", 9100)]


@pytest.mark.skipif(not HAS_WAVE64_AUDITOR, reason="wave64_auditor module not yet merged")
def test_cli_audit_baseline_suppresses_shifted_and_fails_on_new_debt(tmp_path, capsys):
    """crossfire audit --baseline ignores shifted baseline findings and fails on new debt."""
    kfile = tmp_path / "legacy.cu"
    kfile.write_text(
        "#define WARP_SIZE 32\n"
        "__global__ void legacy(int *out) { out[threadIdx.x] = threadIdx.x; }\n",
        encoding="utf-8",
    )
    baseline_path = tmp_path / "baseline.json"
    rc_base = main(
        [
            "audit",
            str(kfile),
            "--target",
            "cdna",
            "--format",
            "json",
            "--output",
            str(baseline_path),
            "--fail-on",
            "none",
        ]
    )
    assert rc_base == 0

    # Shift the pre-existing issue down by 5 blank lines -> still passes with exit 0
    kfile.write_text(
        "\n\n\n\n\n"
        "#define WARP_SIZE 32\n"
        "__global__ void legacy(int *out) { out[threadIdx.x] = threadIdx.x; }\n",
        encoding="utf-8",
    )
    rc_shifted = main(
        [
            "audit",
            str(kfile),
            "--target",
            "cdna",
            "--baseline",
            str(baseline_path),
            "--format",
            "json",
            "--fail-on",
            "error",
        ]
    )
    shifted_out = json.loads(capsys.readouterr().out)
    assert rc_shifted == 0
    assert shifted_out["findings"] == []

    # Introduce a new portability error -> triggers exit code 1 under --fail-on error
    kfile.write_text(
        "\n\n\n\n\n"
        "#define WARP_SIZE 32\n"
        "__global__ void legacy(int *out) {\n"
        "    unsigned m = __ballot_sync(0xFFFFFFFF, threadIdx.x > 0);\n"
        "    out[threadIdx.x] = (int)m;\n"
        "}\n",
        encoding="utf-8",
    )
    rc_new = main(
        [
            "audit",
            str(kfile),
            "--target",
            "cdna",
            "--baseline",
            str(baseline_path),
            "--format",
            "json",
            "--fail-on",
            "error",
        ]
    )
    new_out = json.loads(capsys.readouterr().out)
    assert rc_new == 1
    assert any(f["rule_id"] in ("CF-W64-002", "CF-W64-003") for f in new_out["findings"])
    assert not any(f["rule_id"] == "CF-W64-001" for f in new_out["findings"])


def test_cli_port_includes_error_on_failure(tmp_path, monkeypatch, capsys):
    """crossfire port JSON summary includes exact error string when agent fails."""
    from crossfire.schemas import JobStatus, TranslationResult, VerificationLevel

    cu_file = tmp_path / "fail_port.cu"
    cu_file.write_text("__global__ void k() {}\n", encoding="utf-8")
    out_hip = tmp_path / "fail_port.hip"

    async def fake_run_agent(**kwargs):
        return TranslationResult(
            job_id=kwargs["job_id"],
            status=JobStatus.FAILED,
            verification_level=VerificationLevel.ANALYZED,
            cuda_source=kwargs["cuda_source"],
            translated_code=None,
            iterations=[],
            total_tokens=0,
            total_cost_usd=0.0,
            stub_mode=False,
            error="Upstream Gemini HTTP 429 quota exceeded",
        )

    monkeypatch.setattr("crossfire.agents.graph.run_agent", fake_run_agent)
    rc = main(
        [
            "port",
            str(cu_file),
            "--provider",
            "gemini",
            "--output",
            str(out_hip),
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert summary["status"] == "failed"
    assert summary["iterations"] == 0
    assert summary["error"] == "Upstream Gemini HTTP 429 quota exceeded"
