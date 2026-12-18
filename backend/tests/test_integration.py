"""
Integration tests — exercise the full agent loop and API routes.

These tests use stub mode (ALLOW_STUB_FALLBACK=true, ALLOW_STUB_SANDBOX=true)
so they run without real vLLM, Fireworks API, or Docker sandbox.
"""
import asyncio
import os
from pathlib import Path

import pytest

# Set stub mode for all integration tests
os.environ.setdefault("ALLOW_STUB_FALLBACK", "true")
os.environ.setdefault("ALLOW_STUB_SANDBOX", "true")
os.environ.setdefault("FIREWORKS_API_KEY", "test_key")

from fastapi.testclient import TestClient

from crossfire.agents.graph import run_agent
from crossfire.main import app
from crossfire.schemas import CompileResult, JobStatus, RunResult, VerificationLevel

# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def client(monkeypatch):
    """FastAPI test client with explicit unauthenticated dev/test opt-in."""
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_API", "true")
    return TestClient(app)


@pytest.fixture
def sample_cuda_source():
    """Load a real CUDA sample for testing."""
    samples_dir = Path(__file__).parent.parent.parent / "samples" / "cuda"
    return (samples_dir / "01_vector_add.cu").read_text()


# ============================================================
# API Route Tests
# ============================================================

class TestAPIRoutes:
    """Test FastAPI routes via TestClient."""

    def test_health_endpoint(self, client):
        """GET /health should return 200 with status info."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert "amd_gpu_available" in data

    def test_lifespan_handles_unreachable_vllm(self, monkeypatch):
        """Lifespan startup should not crash when vLLM /health is unreachable."""
        import socket

        from crossfire.config import settings

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            unused_port = sock.getsockname()[1]

        monkeypatch.setenv("ALLOW_UNAUTHENTICATED_API", "true")
        monkeypatch.setattr(settings, "vllm_url", f"http://127.0.0.1:{unused_port}")

        with TestClient(app) as client:
            response = client.get("/health")
            assert response.status_code == 200
            assert response.json()["status"] == "ok"

    def test_root_endpoint(self, client):
        """GET / should return project info."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert data["name"] == "Crossfire"

    def test_list_samples(self, client):
        """GET /api/samples should return list of CUDA samples."""
        response = client.get("/api/samples")
        assert response.status_code == 200
        data = response.json()
        assert "samples" in data
        assert data["count"] == 23
        assert len(data["samples"]) == 23

    def test_get_sample(self, client):
        """GET /api/samples/{filename} should return sample source."""
        response = client.get("/api/samples/01_vector_add.cu")
        assert response.status_code == 200
        data = response.json()
        assert data["filename"] == "01_vector_add.cu"
        assert "__global__" in data["source"]

    def test_get_sample_path_traversal_blocked(self, client):
        """GET /api/samples/../etc/passwd should return 400 (path traversal)."""
        response = client.get("/api/samples/..%2Fetc%2Fpasswd")
        assert response.status_code in (400, 404)

    def test_get_nonexistent_sample(self, client):
        """GET /api/samples/nonexistent.cu should return 404."""
        response = client.get("/api/samples/nonexistent.cu")
        assert response.status_code == 404

    def test_list_jobs_empty(self, client):
        """GET /api/jobs should return empty list initially."""
        response = client.get("/api/jobs")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_translate_endpoint_validation(self, client):
        """POST /api/translate with empty source should return 422."""
        response = client.post("/api/translate", json={"cuda_source": ""})
        assert response.status_code == 422  # Pydantic validation error


# ============================================================
# Agent Loop Integration Tests
# ============================================================

class TestAgentLoop:
    """Test the full agent loop end-to-end (in stub mode)."""

    @pytest.fixture(autouse=True)
    def _isolated_memory(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        from crossfire.memory.store import TranslationMemory

        mem = TranslationMemory(db_path=tmp_path / "test_memory.db")
        monkeypatch.setattr("crossfire.memory.store.get_memory", lambda: mem)

    @pytest.mark.asyncio
    async def test_agent_returns_result(self, sample_cuda_source):
        """Agent should deterministically fail compile in stub sandbox and record translated HIP."""
        result = await asyncio.wait_for(
            run_agent(
                job_id="integration-test-1",
                cuda_source=sample_cuda_source,
                filename="01_vector_add.cu",
                max_iterations=1,  # keep fast
            ),
            timeout=120,
        )
        assert result is not None
        assert result.job_id == "integration-test-1"
        assert result.status == JobStatus.FAILED
        assert result.verification_level == VerificationLevel.TRANSLATED
        assert result.translated_code is not None
        assert "hipMalloc" in result.translated_code
        assert result.cuda_source == sample_cuda_source

    @pytest.mark.asyncio
    async def test_agent_succeeds_with_mocked_sandbox(self, sample_cuda_source, monkeypatch):
        """Agent should return DONE and TEST_VERIFIED when sandbox compile/run match baseline."""
        from crossfire.sandbox.compiler import SandboxClient

        async def fake_compile(self, hip_source, filename="translated.hip", **kwargs):
            return CompileResult(success=True, binary_path="/tmp/fake_vector_add_bin")

        async def fake_run(self, binary_path, inputs, timeout=None):
            return RunResult(success=True, outputs={"max_error": 0.0, "status": "pass"}, exit_code=0)

        monkeypatch.setattr(SandboxClient, "compile", fake_compile)
        monkeypatch.setattr(SandboxClient, "run", fake_run)

        result = await asyncio.wait_for(
            run_agent(
                job_id="integration-test-ok",
                cuda_source=sample_cuda_source,
                filename="01_vector_add.cu",
                max_iterations=1,
            ),
            timeout=120,
        )
        assert result.status == JobStatus.DONE
        assert result.verification_level == VerificationLevel.TEST_VERIFIED
        assert result.diff is not None
        assert result.diff.success is True

    @pytest.mark.asyncio
    async def test_agent_records_analysis(self, sample_cuda_source):
        """Agent should populate the analysis field."""
        result = await asyncio.wait_for(
            run_agent(
                job_id="integration-test-2",
                cuda_source=sample_cuda_source,
                filename="01_vector_add.cu",
                max_iterations=1,
            ),
            timeout=120,
        )
        assert result.analysis is not None
        assert result.analysis.kernel_count >= 1
        assert 0.0 <= result.analysis.difficulty_score <= 1.0

    @pytest.mark.asyncio
    async def test_agent_with_empty_source(self):
        """Agent should handle empty source deterministically with zero detected kernels."""
        result = await asyncio.wait_for(
            run_agent(
                job_id="integration-test-3",
                cuda_source="// empty file\n",
                filename="empty.cu",
                max_iterations=1,
            ),
            timeout=120,
        )
        assert result is not None
        assert result.analysis is not None
        assert result.analysis.kernel_count == 0
        assert result.status == JobStatus.FAILED

    @pytest.mark.asyncio
    async def test_agent_iteration_count_respected(self, sample_cuda_source):
        """Agent should not exceed max_iterations."""
        max_iter = 2
        result = await asyncio.wait_for(
            run_agent(
                job_id="integration-test-4",
                cuda_source=sample_cuda_source,
                filename="01_vector_add.cu",
                max_iterations=max_iter,
            ),
            timeout=180,
        )
        assert len(result.iterations) <= max_iter


# ============================================================
# Baseline Loading Tests
# ============================================================

class TestBaselineLoading:
    """Test that baselines load correctly for all 20 samples."""

    @pytest.mark.asyncio
    async def test_all_baselines_load(self):
        """All 20 samples should have loadable baselines."""
        from crossfire.agents.nodes import _load_baseline_inputs, _load_baseline_outputs

        samples_dir = Path(__file__).parent.parent.parent / "samples" / "cuda"
        for cu_file in sorted(samples_dir.glob("*.cu")):
            outputs = await _load_baseline_outputs(cu_file.name)
            inputs = await _load_baseline_inputs(cu_file.name)
            assert outputs, f"No baseline outputs for {cu_file.name}"
            assert inputs, f"No baseline inputs for {cu_file.name}"

    @pytest.mark.asyncio
    async def test_baseline_outputs_have_status(self):
        """Each baseline output should have a 'status' field."""
        from crossfire.agents.nodes import _load_baseline_outputs

        samples_dir = Path(__file__).parent.parent.parent / "samples" / "cuda"
        for cu_file in sorted(samples_dir.glob("*.cu")):
            outputs = await _load_baseline_outputs(cu_file.name)
            assert "status" in outputs, f"{cu_file.name} baseline missing 'status' field"


# ============================================================
# Middleware Tests
# ============================================================

class TestMiddleware:
    """Test rate limiting and basic auth middleware."""

    def test_health_bypasses_auth(self, client, monkeypatch):
        """Health endpoint should work without auth even when Basic Auth is enabled."""
        monkeypatch.setenv("DEMO_BASIC_AUTH_USER", "demo")
        monkeypatch.setenv("DEMO_BASIC_AUTH_PASS", "supersecret")

        # Protected endpoint must require auth
        unauth_jobs = client.get("/api/jobs")
        assert unauth_jobs.status_code == 401

        # /health must bypass auth
        response = client.get("/health")
        assert response.status_code == 200

    def test_rate_limiting_kicks_in(self, client):
        """After burst limit, should return 429."""
        # Make many requests rapidly (burst is 100)
        statuses = []
        for _ in range(110):
            response = client.get("/api/jobs")
            statuses.append(response.status_code)
        # At least one should be rate limited (429)
        assert 429 in statuses, f"Expected rate limiting, got statuses: {set(statuses)}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
