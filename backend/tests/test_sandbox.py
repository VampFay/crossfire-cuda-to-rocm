"""
Tests for the sandbox client: diff(), security hardening, timeout cleanup,
compiler flags, diagnostics, attestation caching, and direct-exec gating.
"""
from __future__ import annotations

import asyncio
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from crossfire.config import settings
from crossfire.sandbox.compiler import (
    SandboxClient,
    _detect_linker_flags,
    _parse_diagnostics,
)


class TestSandboxDiff:

    def test_identical_outputs_pass(self):
        sandbox = SandboxClient()
        result = sandbox.diff(
            actual={"output": [1.0, 2.0, 3.0]},
            baseline={"output": [1.0, 2.0, 3.0]},
            threshold=1e-5,
        )
        assert result.success is True
        assert result.max_abs_error == 0.0

    def test_large_diff_fails(self):
        sandbox = SandboxClient()
        result = sandbox.diff(
            actual={"output": [1.0, 2.0, 3.0]},
            baseline={"output": [10.0, 20.0, 30.0]},
            threshold=1e-5,
        )
        assert result.success is False
        assert result.max_abs_error == 27.0  # 30 - 3

    def test_small_diff_passes(self):
        sandbox = SandboxClient()
        result = sandbox.diff(
            actual={"output": [1.0, 2.0, 3.0]},
            baseline={"output": [1.0 + 1e-7, 2.0 + 1e-7, 3.0 + 1e-7]},
            threshold=1e-5,
        )
        assert result.success is True

    def test_missing_key_fails(self):
        sandbox = SandboxClient()
        result = sandbox.diff(
            actual={"output": [1.0]},
            baseline={"output": [1.0], "extra_key": [2.0]},
            threshold=1e-5,
        )
        assert result.success is False
        assert "extra_key" in result.mismatched_keys

    def test_empty_baseline_fails(self):
        sandbox = SandboxClient()
        result = sandbox.diff(
            actual={"output": [1.0]},
            baseline={},
            threshold=1e-5,
        )
        assert result.success is False

    def test_scalar_values(self):
        sandbox = SandboxClient()
        result = sandbox.diff(
            actual={"max_error": 1e-7},
            baseline={"max_error": 1e-7},
            threshold=1e-5,
        )
        assert result.success is True

    def test_shape_mismatch_fails(self):
        sandbox = SandboxClient()
        result = sandbox.diff(
            actual={"output": [1.0, 2.0]},
            baseline={"output": [1.0, 2.0, 3.0]},
            threshold=1e-5,
        )
        assert result.success is False
        assert "output" in result.mismatched_keys

    def test_mse_computed(self):
        sandbox = SandboxClient()
        result = sandbox.diff(
            actual={"output": [1.0, 2.0]},
            baseline={"output": [2.0, 3.0]},
            threshold=1e-5,
        )
        # diff = [1, 1], mse = (1^2 + 1^2) / 2 = 1.0
        assert result.mse == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "bad_val",
        [
            float("nan"),
            float("inf"),
            float("-inf"),
        ],
    )
    def test_non_finite_scalar_fails(self, bad_val: float):
        sandbox = SandboxClient()
        result = sandbox.diff(
            actual={"output": bad_val},
            baseline={"output": 1.0},
            threshold=1e-5,
        )
        assert result.success is False
        assert "output" in result.mismatched_keys

        # Even if both baseline and actual are the same non-finite value, it MUST fail
        same_result = sandbox.diff(
            actual={"output": bad_val},
            baseline={"output": bad_val},
            threshold=1e-5,
        )
        assert same_result.success is False
        assert "output" in same_result.mismatched_keys

    @pytest.mark.parametrize(
        "bad_arr",
        [
            [1.0, float("nan")],
            [1.0, float("inf")],
            [1.0, float("-inf")],
        ],
    )
    def test_non_finite_array_fails(self, bad_arr: list[float]):
        sandbox = SandboxClient()
        result = sandbox.diff(
            actual={"output": bad_arr},
            baseline={"output": [1.0, 2.0]},
            threshold=1e-5,
        )
        assert result.success is False
        assert "output" in result.mismatched_keys

        same_result = sandbox.diff(
            actual={"output": bad_arr},
            baseline={"output": bad_arr},
            threshold=1e-5,
        )
        assert same_result.success is False
        assert "output" in same_result.mismatched_keys

    def test_bool_scalar_and_array_rejected(self):
        sandbox = SandboxClient()

        res_scalar = sandbox.diff(
            actual={"output": True},
            baseline={"output": 1},
            threshold=1e-5,
        )
        assert res_scalar.success is False
        assert "output" in res_scalar.mismatched_keys

        res_both_bool = sandbox.diff(
            actual={"output": True},
            baseline={"output": True},
            threshold=1e-5,
        )
        assert res_both_bool.success is False
        assert "output" in res_both_bool.mismatched_keys

        res_arr = sandbox.diff(
            actual={"output": [True, False]},
            baseline={"output": [1.0, 0.0]},
            threshold=1e-5,
        )
        assert res_arr.success is False
        assert "output" in res_arr.mismatched_keys

    def test_upper_bound_keys_and_timing_keys(self):
        sandbox = SandboxClient()

        # max_error <= baseline upper bound passes even when baseline > 1e-5
        res_pass = sandbox.diff(
            actual={"max_error": 0.0002, "status": "pass", "kernel_time_ms": 0.42},
            baseline={"max_error": 0.001, "status": "pass", "kernel_time_ms": 1.0},
            threshold=1e-5,
        )
        assert res_pass.success is True

        # max_error > upper bound fails
        res_fail = sandbox.diff(
            actual={"max_error": 0.002, "status": "pass"},
            baseline={"max_error": 0.001, "status": "pass"},
            threshold=1e-5,
        )
        assert res_fail.success is False
        assert "max_error" in res_fail.mismatched_keys

        # NaN in timing key still fails
        res_bad_timing = sandbox.diff(
            actual={"max_error": 0.0, "kernel_time_ms": float("nan")},
            baseline={"max_error": 0.0, "kernel_time_ms": 1.0},
            threshold=1e-5,
        )
        assert res_bad_timing.success is False
        assert "kernel_time_ms" in res_bad_timing.mismatched_keys


class TestDockerRunCommandBuilder:

    def test_build_docker_run_cmd_security_flags(self):
        sandbox = SandboxClient(image="rocm/test:latest")
        cmd = sandbox._build_docker_run_cmd(
            "/tmp/crossfire_job_abc",
            ["hipcc", "/work/test.hip", "-o", "/work/out"],
            interactive=False,
            read_only_work=False,
        )

        assert cmd[:3] == ["docker", "run", "--rm"]
        assert "--network=none" in cmd
        assert "--read-only" in cmd
        assert "--cap-drop=ALL" in cmd
        assert "--pids-limit=64" in cmd
        assert f"--memory={settings.sandbox_memory_gb}g" in cmd

        user_idx = cmd.index("--user")
        assert cmd[user_idx + 1] == "65534:65534"

        vol_idx = cmd.index("-v")
        assert cmd[vol_idx + 1] == "/tmp/crossfire_job_abc:/work:rw"
        assert not any(".env" in arg for arg in cmd)

    def test_build_docker_run_cmd_read_only_work_for_run(self):
        sandbox = SandboxClient(image="rocm/test:latest")
        cmd = sandbox._build_docker_run_cmd(
            "/tmp/crossfire_job_abc",
            ["/work/out"],
            interactive=True,
            read_only_work=True,
        )
        assert "-i" in cmd
        vol_idx = cmd.index("-v")
        assert cmd[vol_idx + 1] == "/tmp/crossfire_job_abc:/work:ro"


class TestDirectExecGating:

    @pytest.mark.asyncio
    async def test_compile_direct_blocked_by_default(self, monkeypatch):
        monkeypatch.delenv("ALLOW_UNSAFE_LOCAL_EXEC", raising=False)
        spawn_mock = AsyncMock()
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_mock)

        sandbox = SandboxClient()
        res = await sandbox.compile_direct("int main() { return 0; }")

        assert res.success is False
        assert res.errors is not None
        assert "ALLOW_UNSAFE_LOCAL_EXEC" in res.errors
        spawn_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_direct_blocked_by_default(self, monkeypatch):
        monkeypatch.setenv("ALLOW_UNSAFE_LOCAL_EXEC", "false")
        spawn_mock = AsyncMock()
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_mock)

        sandbox = SandboxClient()
        res = await sandbox.run_direct("/tmp/fake_bin", {"n": 1})

        assert res.success is False
        assert res.stderr is not None
        assert "ALLOW_UNSAFE_LOCAL_EXEC" in res.stderr
        spawn_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_direct_allowed_when_env_true(self, monkeypatch):
        monkeypatch.setenv("ALLOW_UNSAFE_LOCAL_EXEC", "true")

        fake_proc = MagicMock()
        fake_proc.pid = 4242
        fake_proc.returncode = 0
        fake_proc.communicate = AsyncMock(return_value=(b'{"ok": 1}', b""))
        spawn_mock = AsyncMock(return_value=fake_proc)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_mock)

        sandbox = SandboxClient()
        res = await sandbox.run_direct("/tmp/fake_bin", {"n": 1}, timeout=5)

        assert res.success is True
        assert res.outputs == {"ok": 1}
        assert spawn_mock.call_args.kwargs.get("start_new_session") is True


class TestSubprocessTimeoutsAndCleanup:

    @pytest.mark.asyncio
    async def test_compile_timeout_kills_process_group_and_cleans_tmp(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tempfile_mod := __import__("tempfile"), "gettempdir", lambda: str(tmp_path))
        sandbox = SandboxClient()
        monkeypatch.setattr(sandbox, "is_available", lambda: True)

        fake_proc = MagicMock()
        fake_proc.pid = 99991
        fake_proc.communicate = AsyncMock(side_effect=TimeoutError)
        fake_proc.wait = AsyncMock(return_value=-9)

        spawn_mock = AsyncMock(return_value=fake_proc)
        killpg_mock = MagicMock()
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_mock)
        monkeypatch.setattr("crossfire.sandbox.compiler.os.killpg", killpg_mock)

        res = await sandbox.compile("__global__ void k() {}", filename="kernel.hip")

        assert res.success is False
        assert "timeout" in (res.errors or "").lower()
        assert spawn_mock.call_args.kwargs.get("start_new_session") is True
        killpg_mock.assert_called_once_with(99991, signal.SIGKILL)
        fake_proc.wait.assert_awaited_once()
        # No leaked temp job directories or source files
        assert list(tmp_path.glob("crossfire_job_*")) == []
        assert tempfile_mod.gettempdir() == str(tmp_path)

    @pytest.mark.asyncio
    async def test_run_timeout_kills_process_group(self, monkeypatch):
        sandbox = SandboxClient()
        monkeypatch.setattr(sandbox, "is_available", lambda: True)

        fake_proc = MagicMock()
        fake_proc.pid = 88882
        fake_proc.communicate = AsyncMock(side_effect=TimeoutError)
        fake_proc.wait = AsyncMock(return_value=-9)

        spawn_mock = AsyncMock(return_value=fake_proc)
        killpg_mock = MagicMock()
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_mock)
        monkeypatch.setattr("crossfire.sandbox.compiler.os.killpg", killpg_mock)

        res = await sandbox.run("/tmp/crossfire_job_xyz/out", {"n": 4}, timeout=2)

        assert res.success is False
        assert "timeout" in (res.stderr or "").lower()
        assert spawn_mock.call_args.kwargs.get("start_new_session") is True
        killpg_mock.assert_called_once_with(88882, signal.SIGKILL)
        fake_proc.wait.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_compile_success_deletes_src_and_captures_stderr_warnings(self, monkeypatch, tmp_path):
        monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
        monkeypatch.setattr(settings, "pytorch_rocm_arch", "gfx90a")

        sandbox = SandboxClient()
        monkeypatch.setattr(sandbox, "is_available", lambda: True)
        monkeypatch.setattr(
            sandbox,
            "collect_attestation_async",
            AsyncMock(return_value={"hipcc_version": "HIP version: 6.3"}),
        )

        stderr_msg = (
            b"/work/kernel.hip:3:9: warning: unused variable 'x' [-Wunused-variable]\n"
            b"    int x = 0;\n"
        )
        fake_proc = MagicMock()
        fake_proc.pid = 55555
        fake_proc.returncode = 0
        fake_proc.communicate = AsyncMock(return_value=(b"", stderr_msg))

        spawn_mock = AsyncMock(return_value=fake_proc)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_mock)

        hip_code = "#include <miopen/miopen.h>\nint main() { return 0; }\n"
        res = await sandbox.compile(hip_code, filename="kernel.hip")

        assert res.success is True
        assert res.warnings is not None
        assert "unused variable 'x'" in res.warnings
        assert len(res.diagnostics) == 1
        assert res.diagnostics[0].severity == "warning"
        assert res.diagnostics[0].line == 3
        assert "--offload-arch=gfx90a" in res.compiler_flags
        assert "-lMIOpen" in res.compiler_flags
        # Source file must have been deleted even on compile success
        assert res.binary_path is not None
        job_dir = Path(res.binary_path).parent
        assert not (job_dir / "kernel.hip").exists()
        # Cleanup removes the empty job_dir too
        sandbox._cleanup_files(res.binary_path)
        assert not job_dir.exists()


class TestLinkerFlagsDiagnosticsAndAttestation:

    def test_detect_linker_flags(self):
        assert _detect_linker_flags("#include <hip/hip_runtime.h>") == []
        flags = _detect_linker_flags(
            "#include <hipblas/hipblas.h>\n"
            "#include <miopen/miopen.h>\n"
            "#include <hipfft.h>\n"
            "#include <hiprand.h>\n"
            "#include <rocsparse/rocsparse.h>\n"
            "#include <rocsolver/rocsolver.h>\n"
        )
        assert flags == [
            "-lhipblas",
            "-lMIOpen",
            "-lhipfft",
            "-lhiprand",
            "-lrocsparse",
            "-lrocsolver",
        ]

    def test_parse_diagnostics(self):
        stderr = (
            "/work/k.hip:12:5: error: use of undeclared identifier 'cudaMalloc'\n"
            "    cudaMalloc(&d, 4);\n"
            "1 error generated.\n"
        )
        diags = _parse_diagnostics(stderr)
        assert len(diags) == 1
        assert diags[0].file == "/work/k.hip"
        assert diags[0].line == 12
        assert diags[0].column == 5
        assert diags[0].severity == "error"
        assert "cudaMalloc" in diags[0].message
        assert diags[0].code_snippet == "    cudaMalloc(&d, 4);"

    @pytest.mark.asyncio
    async def test_attestation_sync_cached_and_async(self, monkeypatch):
        calls = 0

        def fake_subproc_run(cmd, **_kwargs):
            nonlocal calls
            calls += 1
            if cmd[0] == "hipcc":
                return SimpleNamespace(returncode=0, stdout="HIP version: 6.3.1\n")
            if cmd[0] == "rocm-smi":
                return SimpleNamespace(returncode=0, stdout="GPU[0]: AMD Instinct MI300X\n")
            return SimpleNamespace(returncode=1, stdout="")

        monkeypatch.setattr("crossfire.sandbox.compiler.subprocess.run", fake_subproc_run)
        monkeypatch.setattr("crossfire.sandbox.compiler.os.path.exists", lambda _p: False)

        sandbox = SandboxClient()
        sync_first = sandbox.collect_attestation()
        assert sync_first["gpu_model"] == "AMD Instinct MI300X"
        calls_after_first = calls
        assert calls_after_first >= 2

        sync_second = sandbox.collect_attestation()
        assert sync_second == sync_first
        assert calls == calls_after_first  # cached

        async_res = await sandbox.collect_attestation_async()
        assert async_res == sync_first
        assert calls == calls_after_first  # still cached

    @pytest.mark.asyncio
    async def test_exec_uses_arg_list_without_bash_c(self, monkeypatch):
        fake_proc = MagicMock()
        fake_proc.pid = 1234
        fake_proc.communicate = AsyncMock(return_value=(b"ok", b""))
        spawn_mock = AsyncMock(return_value=fake_proc)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_mock)

        sandbox = SandboxClient(container="c-test")
        await sandbox._exec(["ls", "-la", "/workspace"])

        called_args = spawn_mock.call_args.args
        assert called_args == ("docker", "exec", "c-test", "ls", "-la", "/workspace")
        assert "bash" not in called_args
        assert "-c" not in called_args


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
