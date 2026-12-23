"""Regression tests for v1.0.0 pre-release bug fixes."""
from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


def test_audit_path_skips_external_and_broken_dir_symlinks(tmp_path: Path) -> None:
    """audit_path() must not crash when a repo contains external or broken dir symlinks."""
    from crossfire.analyzers.wave64_auditor import audit_path

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.cu").write_text("__device__ void f() { int x = __ballot_sync(0xffffffff, 1); }\n")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "kernel.cu").write_text(
        "__global__ void k(int* out) { out[0] = __ballot_sync(0xffffffff, 1); }\n"
    )
    (repo / "ext_dir_link").symlink_to(outside)
    (repo / "broken_dir_link").symlink_to(tmp_path / "does_not_exist")

    findings = audit_path(repo, target="cdna")
    files = {Path(f.file).name for f in findings}
    assert "kernel.cu" in files
    assert "secret.cu" not in files


def test_rag_corpus_packaged_and_auto_populate_uses_it() -> None:
    """CURATED_CHUNKS must be importable from crossfire.rag.corpus and used by RAGRetriever."""
    from crossfire.rag.corpus import CURATED_CHUNKS
    from crossfire.rag.retriever import RAGRetriever

    assert isinstance(CURATED_CHUNKS, list)
    assert len(CURATED_CHUNKS) >= 10
    assert all("id" in c and "text" in c for c in CURATED_CHUNKS)

    retriever = RAGRetriever()
    mock_collection = MagicMock()
    retriever._collection = mock_collection
    retriever._auto_populate()

    mock_collection.upsert.assert_called_once()
    kwargs = mock_collection.upsert.call_args.kwargs
    assert len(kwargs["ids"]) == len(CURATED_CHUNKS)
    assert len(kwargs["documents"]) == len(CURATED_CHUNKS)


def test_migrate_setup_py_preserves_valid_python_syntax_on_single_line() -> None:
    """migrate_setup_py() must produce syntactically valid Python for single-line dicts."""
    from crossfire.migration.build_migrator import migrate_setup_py

    source = (
        "from setuptools import setup\n"
        "from torch.utils.cpp_extension import BuildExtension, CUDAExtension\n"
        "setup(ext_modules=[CUDAExtension('ext', ['ext.cu'], "
        "extra_compile_args={'cxx': ['-O3'], 'nvcc': ['-O3', '-arch=sm_80']})])\n"
    )
    migrated, notes = migrate_setup_py(source)
    ast.parse(migrated)  # Must not raise SyntaxError
    assert "'hipcc'" in migrated
    assert "--offload-arch=gfx942" in migrated
    assert any("hipcc" in n for n in notes)


def test_inventory_repository_works_under_hidden_or_build_parent_dir(tmp_path: Path) -> None:
    """inventory_repository() must only exclude hidden/build dirs relative to repo_root."""
    from crossfire.migration.planner import inventory_repository

    for parent_name in (".cache_parent", "build"):
        repo = tmp_path / parent_name / "my_cuda_repo"
        repo.mkdir(parents=True)
        (repo / "vec.cu").write_text("__global__ void k(float* x) { x[0] = 1.0f; }\n")
        # An internal .hidden or build dir inside the repo should still be skipped
        internal_build = repo / "build"
        internal_build.mkdir()
        (internal_build / "ignored.cu").write_text("__global__ void ignored() {}\n")

        inv = inventory_repository(repo)
        names = {item.path.name for item in inv}
        assert "vec.cu" in names
        assert "ignored.cu" not in names


@pytest.mark.asyncio
async def test_port_no_sandbox_injects_static_audit_and_restores_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_port_no_sandbox() must inject CDNA audit guidance and restore ALLOW_STUB_SANDBOX."""
    from crossfire import cli
    from crossfire.models.base import ModelResponse

    monkeypatch.delenv("ALLOW_STUB_SANDBOX", raising=False)
    captured: dict[str, str] = {}

    class FakeClient:
        async def translate(self, cuda_source: str, rag_context: str = "", **kwargs):
            captured["rag_context"] = rag_context
            return ModelResponse(
                code="#include <hip/hip_runtime.h>\n__global__ void k() {}\n",
                tokens_used=10,
                cost_usd=0.0,
                used_stub=False,
                model_name="fake-model",
            )

    monkeypatch.setattr(cli, "_retrieve_rag_context", lambda _src: "")
    monkeypatch.setattr(
        "crossfire.models.registry.ProviderRegistry.get_client",
        lambda self, provider=None, model=None: FakeClient(),
    )

    cuda_src = "__global__ void k(int* out) { out[0] = __ballot_sync(0xffffffff, 1); }\n"
    code, meta = await cli._port_no_sandbox(cuda_src, "reduce.cu", "anthropic")
    assert "__global__" in code
    assert meta["provider"] == "anthropic"
    assert "Static Portability Audit Findings" in captured["rag_context"]
    assert "CF-W64-" in captured["rag_context"]
    assert "ALLOW_STUB_SANDBOX" not in os.environ


@pytest.mark.asyncio
async def test_run_verify_restores_rocm_arch_env_and_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """_run_verify() must restore PYTORCH_ROCM_ARCH env and settings after execution."""
    from crossfire import cli
    from crossfire.config import settings
    from crossfire.schemas import CompileResult

    hip_file = tmp_path / "sample.hip"
    hip_file.write_text("#include <hip/hip_runtime.h>\nint main() { return 0; }\n")

    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx942")
    monkeypatch.setattr(settings, "pytorch_rocm_arch", "gfx942")

    fake_sandbox = SimpleNamespace(
        is_available=lambda: True,
        is_direct_mode=lambda: False,
        compile=AsyncMock(
            return_value=CompileResult(success=False, errors="mock compile fail")
        ),
    )
    monkeypatch.setattr("crossfire.sandbox.compiler.SandboxClient", lambda: fake_sandbox)

    payload, verified = await cli._run_verify(hip_file, None, "gfx1100")
    assert not verified
    assert payload["arch"] == "gfx1100"
    assert os.environ.get("PYTORCH_ROCM_ARCH") == "gfx942"
    assert settings.pytorch_rocm_arch == "gfx942"


def test_version_is_1_0_0_and_hip_suffix_handling() -> None:
    """Package version must be 1.0.0 and .cuh filenames must map cleanly to .hip."""
    import crossfire
    from crossfire.config import settings

    assert crossfire.__version__ == "1.0.0"
    assert settings.app_version == "1.0.0"
    assert Path("my_cuda_header.cuh").with_suffix(".hip").name == "my_cuda_header.hip"
