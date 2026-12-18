"""Wave 3 unit and integration tests: cleanup, host workdir, DAG, build migrator, profiler, samples."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from crossfire.agents.graph import run_agent
from crossfire.cli import main as cli_main
from crossfire.config import settings
from crossfire.main import app
from crossfire.migration.build_migrator import (
    generate_build_patches,
    migrate_cmake,
    migrate_setup_py,
)
from crossfire.migration.planner import resolve_dependency_dag
from crossfire.sandbox.compiler import SandboxClient
from crossfire.sandbox.profiler import parse_rocprofv3_output, profile_binary
from crossfire.schemas import CompileResult


class TestWave1BClosures:
    """Verify job_dir cleanup on abort and SANDBOX_HOST_WORKDIR alignment."""

    @pytest.mark.asyncio
    async def test_run_agent_cleans_job_dir_when_aborted_before_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        job_dir = tmp_path / "crossfire_job_deadbeef"
        job_dir.mkdir()
        bin_path = job_dir / "deadbeef_out"
        bin_path.write_text("elf")

        async def fake_compile(self, hip_source: str, filename: str = "translated.hip", **kwargs):
            return CompileResult(success=True, binary_path=str(bin_path))

        async def aborting_run(self, binary_path: str, inputs: dict, timeout=None):
            raise RuntimeError("aborted before run completed")

        monkeypatch.setattr(SandboxClient, "compile", fake_compile)
        monkeypatch.setattr(SandboxClient, "run", aborting_run)

        result = await run_agent(
            job_id="abort-cleanup-1",
            cuda_source="__global__ void k() {}",
            filename="k.cu",
            max_iterations=1,
        )
        assert result.status.value == "failed"
        assert not job_dir.exists()

    def test_sandbox_host_workdir_maps_bind_mount(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "sandbox_host_workdir", "/host/var/crossfire")
        client = SandboxClient()
        cmd = client._build_docker_run_cmd(
            "/container/tmp/crossfire_job_1234",
            ["hipcc", "/work/a.hip"],
            extra_ro_mounts=[("/host/var/crossfire/inc", "/work_inc_0")],
        )
        assert "/host/var/crossfire/crossfire_job_1234:/work:rw" in cmd
        assert "/host/var/crossfire/inc:/work_inc_0:ro" in cmd

    @pytest.mark.asyncio
    async def test_compile_supports_include_dirs_and_nvidia_platform(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        inc_dir = tmp_path / "include"
        inc_dir.mkdir()
        captured_cmds: list[list[str]] = []

        class FakeProc:
            returncode = 0

            async def communicate(self, input=None):
                return b"", b""

            async def wait(self):
                return 0

        async def fake_exec(*cmd, **kwargs):
            captured_cmds.append(list(cmd))
            return FakeProc()

        monkeypatch.setattr(SandboxClient, "is_available", lambda self: True)
        monkeypatch.setattr("crossfire.sandbox.compiler.asyncio.create_subprocess_exec", fake_exec)
        monkeypatch.setattr(
            SandboxClient,
            "collect_attestation_async",
            lambda self: __import__("asyncio").sleep(0, result={"hipcc_version": "hipcc 6.2"}),
        )

        client = SandboxClient()
        res = await client.compile(
            '#include "helper.cuh"\n__global__ void k() {}\n',
            filename="k.hip",
            include_dirs=[str(inc_dir)],
            hip_platform="nvidia",
            allowed_include_roots=[str(tmp_path)],
        )
        assert res.success is True
        assert captured_cmds
        cmd = captured_cmds[0]
        assert "HIP_PLATFORM=nvidia" in cmd
        assert "-I" in cmd and "/work_inc_0" in cmd
        assert any(arg.endswith(":/work_inc_0:ro") for arg in cmd)
        if res.binary_path:
            client._cleanup_files(res.binary_path)


class TestSampleAndBaselineFixes:
    """Verify Wave 3 sample & baseline fixes."""

    def test_conv2d_baseline_is_484(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent.parent
        baseline = json.loads(
            (repo_root / "samples" / "baselines" / "08_conv2d_outputs.json").read_text()
        )
        assert baseline["output_sum"] == 484.0
        assert baseline["expected"] == 484.0
        cu_src = (repo_root / "samples" / "cuda" / "08_conv2d.cu").read_text()
        assert "9.0f * out_n * out_c * out_h * out_w" not in cu_src

    def test_flash_attn_uses_full_seq_scores_and_seeded_inputs(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent.parent
        src = (repo_root / "samples" / "cuda" / "20_flash_attn.cu").read_text()
        assert "float scores[SEQ];" in src
        assert "scores[k_row % BLOCK]" not in src
        assert "scores[k_row] = score;" in src
        assert "((i * 7 + 3) % 19)" in src

    def test_hello_world_has_numeric_verification_key(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent.parent
        baseline = json.loads(
            (repo_root / "samples" / "baselines" / "09_hello_world_outputs.json").read_text()
        )
        assert baseline["verified_threads"] == 1
        diff = SandboxClient().diff({"verified_threads": 1, "status": "pass"}, baseline)
        assert diff.success is True

    def test_events_excludes_kernel_time_ms_from_strict_diff(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent.parent
        baseline = json.loads(
            (repo_root / "samples" / "baselines" / "18_events_outputs.json").read_text()
        )
        diff = SandboxClient().diff(
            {"kernel_time_ms": 42.75, "max_error": 0.0, "status": "pass"},
            baseline,
        )
        assert diff.success is True

    def test_pytorch_ext_has_no_hackathon_comment(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent.parent
        src = (repo_root / "samples" / "cuda" / "07_pytorch_ext.cu").read_text()
        assert "hackathon" not in src.lower()


class TestMultiFileMigrationAndBuildPatches:
    """Verify DAG dependency resolution, build_migrator, /api/translate-repo, and CLI dir port."""

    def test_resolve_dependency_dag_orders_and_collects_includes(self, tmp_path: Path) -> None:
        inc_dir = tmp_path / "include"
        src_dir = tmp_path / "src"
        inc_dir.mkdir()
        src_dir.mkdir()

        (inc_dir / "math_ops.cuh").write_text("#pragma once\n__device__ float add1(float x) { return x + 1.0f; }\n")
        (src_dir / "kernel.cu").write_text('#include "include/math_ops.cuh"\n__global__ void k(float* a) { a[0] = add1(a[0]); }\n')

        dag = resolve_dependency_dag(tmp_path)
        assert len(dag) == 1
        assert dag[0]["path"] == "src/kernel.cu"
        assert dag[0]["dependencies"] == ["include/math_ops.cuh"]
        assert str(inc_dir.resolve()) in dag[0]["include_dirs"]

    def test_build_migrator_generates_git_apply_patches(self, tmp_path: Path) -> None:
        cmake = tmp_path / "CMakeLists.txt"
        cmake.write_text(
            "cmake_minimum_required(VERSION 3.20)\n"
            "project(demo LANGUAGES CXX CUDA)\n"
            "find_package(CUDA REQUIRED)\n"
            "cuda_add_executable(app main.cu)\n"
            "target_link_libraries(app cublas cudnn)\n"
        )
        setup_py = tmp_path / "setup.py"
        setup_py.write_text(
            "from setuptools import setup\n"
            "from torch.utils.cpp_extension import BuildExtension, CUDAExtension\n"
            "setup(ext_modules=[CUDAExtension('ext', ['ext.cu'], extra_compile_args={'nvcc': ['-O3', '-arch=sm_80']})])\n"
        )

        cmake_out, cmake_notes = migrate_cmake(cmake.read_text())
        assert "find_package(HIP REQUIRED)" in cmake_out
        assert "hip_add_executable(" in cmake_out
        assert "hip::hipblas" in cmake_out and "MIOpen" in cmake_out
        assert cmake_notes

        setup_out, setup_notes = migrate_setup_py(setup_py.read_text())
        assert "'hipcc'" in setup_out
        assert "--offload-arch=gfx942" in setup_out
        assert any("CUDAExtension" in n for n in setup_notes)

        bundle = generate_build_patches(tmp_path)
        assert len(bundle.patches) == 2
        assert "--- a/CMakeLists.txt" in bundle.combined_patch
        assert "+++ b/CMakeLists.txt" in bundle.combined_patch
        assert "--- a/setup.py" in bundle.combined_patch

    def test_translate_repo_wires_planner_dag_and_build_patches(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from crossfire.utils import repo_cloner

        clone_dir = tmp_path / "crossfire_repo_xyz" / "proj"
        inc_dir = clone_dir / "include"
        inc_dir.mkdir(parents=True)
        (inc_dir / "vec.cuh").write_text("__device__ float f(float x) { return x; }\n")
        cu_src = '#include "include/vec.cuh"\n__global__ void k(float* x) { x[0] = f(x[0]); }\n'
        (clone_dir / "main.cu").write_text(cu_src)
        (clone_dir / "CMakeLists.txt").write_text("find_package(CUDA REQUIRED)\n")

        async def fake_fetch(repo_url: str, file_pattern: str = "**/*.cu") -> dict:
            return {
                "owner": "octocat",
                "repo": "proj",
                "clone_path": str(clone_dir),
                "file_count": 1,
                "files": [
                    {"path": "main.cu", "filename": "main.cu", "size_bytes": len(cu_src), "source": cu_src}
                ],
            }

        seen_include_dirs: list[list[str]] = []

        from crossfire.schemas import JobStatus, TranslationResult

        async def real_result_run_agent(**kwargs):
            seen_include_dirs.append(kwargs.get("include_dirs") or [])
            return TranslationResult(
                job_id=kwargs["job_id"],
                status=JobStatus.DONE,
                cuda_source=kwargs["cuda_source"],
                translated_code="__global__ void k(float* x) {}",
            )

        monkeypatch.setattr(repo_cloner, "fetch_repo_contents", fake_fetch)
        monkeypatch.setattr("crossfire.agents.graph.run_agent", real_result_run_agent)
        monkeypatch.setattr("crossfire.config.settings.redis_url", "redis://127.0.0.1:1/0")
        monkeypatch.setenv("ALLOW_UNAUTHENTICATED_API", "true")

        resp = TestClient(app).post(
            "/api/translate-repo",
            json={"repo_url": "octocat/proj", "file_pattern": "**/*.cu"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["migration_plan"]["cuda_translation_units"] == 2
        assert body["dependency_order"] == ["main.cu"]
        assert "find_package(HIP REQUIRED)" in body["build_patches"]
        assert seen_include_dirs and str(inc_dir.resolve()) in seen_include_dirs[0]

    def test_cli_port_directory_creates_hip_and_build_patch(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        proj = tmp_path / "cuda_proj"
        inc = proj / "include"
        inc.mkdir(parents=True)
        (inc / "common.cuh").write_text("#define SCALE 2.0f\n")
        (proj / "vec.cu").write_text('#include "include/common.cuh"\n__global__ void v(float* x) { x[0] *= SCALE; }\n')
        (proj / "CMakeLists.txt").write_text("find_package(CUDA REQUIRED)\n")

        out_dir = tmp_path / "hip_out"
        rc = cli_main(["port", str(proj), "--no-sandbox", "--output", str(out_dir)])
        assert rc == 0
        assert (out_dir / "vec.hip").is_file()
        assert (out_dir / "build_migration.patch").is_file()
        summary = json.loads(capsys.readouterr().out)
        assert summary["files"][0]["source"] == "vec.cu"
        assert summary["files"][0]["dependencies"] == ["include/common.cuh"]


class TestRocprofv3Profiler:
    """Verify rocprofv3 CSV/JSON parsing and NOT_INSTALLED degradation."""

    def test_parse_rocprofv3_csv(self) -> None:
        csv_fixture = (
            "Kernel_Name,Dispatch_Id,Start_Timestamp,End_Timestamp,DurationNs\n"
            "vector_add,1,1000,1500000,1500000\n"
            "vector_add,2,2000000,4000000,2000000\n"
            "vector_add,3,5000000,8000000,3000000\n"
        )
        bench = parse_rocprofv3_output(csv_fixture, fmt="csv")
        assert bench.repetitions == 3
        assert bench.rocm_median_ms == pytest.approx(2.0)
        assert bench.rocm_p90_ms == pytest.approx(2.8)
        assert bench.rocm_p95_ms == pytest.approx(2.9)

    def test_parse_rocprofv3_json(self) -> None:
        json_fixture = json.dumps({
            "kernels": [
                {"name": "reduce", "duration_ns": 1_000_000},
                {"name": "reduce", "duration_ns": 4_000_000},
            ]
        })
        bench = parse_rocprofv3_output(json_fixture)
        assert bench.repetitions == 2
        assert bench.rocm_median_ms == pytest.approx(2.5)
        assert bench.rocm_p95_ms == pytest.approx(3.85)

    @pytest.mark.asyncio
    async def test_profile_binary_not_installed_degrades_gracefully(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("crossfire.sandbox.profiler.shutil.which", lambda name: None)
        res = await profile_binary("/tmp/does_not_matter")
        assert res.status == "NOT_INSTALLED"
        assert res.benchmark is None
        assert "not found" in res.message.lower()
        assert os.path.basename("/tmp/does_not_matter") == "does_not_matter"
