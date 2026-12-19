"""Tests verifying the labeled Wave64 accuracy benchmark corpus and hardware runner."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from run_accuracy_benchmark import CORPUS, run_accuracy_benchmark
from run_hardware_validation import main as hw_main
from run_hipcc_compile_benchmark import (
    _extract_error_excerpt,
    classify_compile_result,
)
from run_hipcc_compile_benchmark import (
    main as hipcc_bench_main,
)

from crossfire.analyzers.wave64_auditor import _RULE_CATALOG
from crossfire.schemas import CompileResult, DiffResult, RunResult


class TestAccuracyBenchmark:
    """Verify labeled ground-truth corpus hits 100% precision and 100% recall."""

    def test_corpus_covers_all_rules_with_100_percent_precision_and_recall(self) -> None:
        assert len(CORPUS) >= 45
        report = run_accuracy_benchmark()

        assert report["total_cases"] == len(CORPUS)
        assert report["positive_cases"] >= 30
        assert report["negative_control_cases"] >= 12
        assert report["exact_case_matches"] == report["total_cases"]

        summary = report["summary"]
        assert summary["fp"] == 0, f"Unexpected false positives: {report['cases']}"
        assert summary["fn"] == 0, f"Unexpected false negatives: {report['cases']}"
        assert summary["precision"] == 1.0
        assert summary["recall"] == 1.0
        assert summary["f1"] == 1.0
        assert summary["fpr"] == 0.0

        for rule_id in _RULE_CATALOG:
            assert rule_id in report["per_rule"], f"Missing rule {rule_id} in report"
            stats = report["per_rule"][rule_id]
            assert stats["tp"] >= 2, f"Rule {rule_id} needs >= 2 positive benchmark cases"
            assert stats["tn"] >= 15, f"Rule {rule_id} needs >= 15 negative controls"
            assert stats["precision"] == 1.0
            assert stats["recall"] == 1.0

    def test_saved_accuracy_results_json_is_valid_and_in_sync(self) -> None:
        results_path = BENCH_DIR / "accuracy_results.json"
        assert results_path.is_file()
        saved = json.loads(results_path.read_text(encoding="utf-8"))
        assert saved["total_cases"] == len(CORPUS)
        assert saved["rules_covered"] == len(_RULE_CATALOG)
        assert saved["summary"]["precision"] == 1.0
        assert saved["summary"]["recall"] == 1.0


class TestHardwareValidationRunner:
    """Verify run_hardware_validation.py refuses fake passes and records real metrics."""

    def test_refuses_to_run_without_rocm_unless_allow_stub(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from crossfire.sandbox.compiler import SandboxClient

        samples_dir = tmp_path / "samples" / "cuda"
        samples_dir.mkdir(parents=True)
        (samples_dir / "01_vec.cu").write_text("__global__ void k() {}\n", encoding="utf-8")

        monkeypatch.setattr(SandboxClient, "is_available", lambda self: False)
        monkeypatch.setattr(SandboxClient, "is_direct_mode", lambda self: False)

        out_json = tmp_path / "hw.json"
        rc = hw_main(["--samples-dir", str(samples_dir), "--output", str(out_json)])
        assert rc == 1
        assert not out_json.exists()

    def test_records_metrics_when_sandbox_passes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from crossfire.sandbox.compiler import SandboxClient

        samples_dir = tmp_path / "samples" / "cuda"
        baselines_dir = tmp_path / "samples" / "baselines"
        samples_dir.mkdir(parents=True)
        baselines_dir.mkdir(parents=True)

        (samples_dir / "01_vec.cu").write_text("__global__ void k() {}\n", encoding="utf-8")
        (baselines_dir / "01_vec_inputs.json").write_text(json.dumps({"n": 8}), encoding="utf-8")
        (baselines_dir / "01_vec_outputs.json").write_text(json.dumps({"sum": 8.0}), encoding="utf-8")

        monkeypatch.setattr(SandboxClient, "is_available", lambda self: True)

        async def fake_att(self):
            return {
                "gpu_model": "AMD Instinct MI300X",
                "architecture": "gfx942",
                "rocm_version": "7.2.3",
                "hipcc_version": "HIP version: 6.2.0",
                "stub_mode": False,
            }

        async def fake_compile(self, hip_source, filename="translated.hip", **kwargs):
            return CompileResult(success=True, binary_path=str(tmp_path / "bin"), compile_time_ms=15)

        async def fake_run(self, binary_path, inputs, timeout=None):
            return RunResult(success=True, outputs={"sum": 8.0}, runtime_ms=2, exit_code=0)

        def fake_diff(self, actual, baseline, threshold=1e-5, baseline_source="analytical"):
            return DiffResult(success=True, max_abs_error=0.0, mse=0.0, threshold=threshold)

        monkeypatch.setattr(SandboxClient, "collect_attestation_async", fake_att)
        monkeypatch.setattr(SandboxClient, "compile", fake_compile)
        monkeypatch.setattr(SandboxClient, "run", fake_run)
        monkeypatch.setattr(SandboxClient, "diff", fake_diff)
        monkeypatch.setattr(SandboxClient, "_cleanup_files", lambda self, *p: None)

        out_json = tmp_path / "hw_ok.json"
        rc = hw_main(["--samples-dir", str(samples_dir), "--arch", "gfx942", "--output", str(out_json)])
        assert rc == 0
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["environment"]["gpu_model"] == "AMD Instinct MI300X"
        assert data["environment"]["gfx_arch"] == "gfx942"
        assert data["summary"]["differentially_verified"] == 1
        row = data["results"][0]
        assert row["compile_success"] is True
        assert row["execution_success"] is True
        assert row["differentially_verified"] is True
        assert row["verification_level"] == "differentially_verified"
        assert row["max_abs_err"] == 0.0
        assert row["kernel_latency_ms"] == 2


class TestHipccCompileBenchmark:
    """Verify classify_compile_result and run_hipcc_compile_benchmark.py."""

    def test_classify_compile_result_categories(self) -> None:
        assert classify_compile_result(0, "") == "compiled"
        assert (
            classify_compile_result(1, "fatal error: 'miopen/miopen.h' file not found")
            == "missing_optional_lib"
        )
        assert (
            classify_compile_result(1, "error: 'hipblas.h' file not found")
            == "missing_optional_lib"
        )
        assert (
            classify_compile_result(
                1, "fatal error: torch/extension.h: No such file or directory"
            )
            == "missing_optional_lib"
        )
        assert (
            classify_compile_result(
                1, "kernel.hip:4:12: error: '__HIP_NO_IMAGE_SUPPORT' use of undeclared identifier 'tex2D'"
            )
            == "hipcc_error"
        )
        assert (
            classify_compile_result(1, "kernel.hip:7:5: error: use of undeclared identifier 'foo'")
            == "hipcc_error"
        )

    def test_hipcc_compile_benchmark_schema_silent_hazards_and_min_compiled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import subprocess

        import run_hipcc_compile_benchmark as hipcc_bench

        samples_dir = tmp_path / "samples"
        samples_dir.mkdir()
        (samples_dir / "01_w64_hazard.cu").write_text(
            "#define WARP_SIZE 32\n"
            "__global__ void reduce(int *out) { out[threadIdx.x & 31] = 1; }\n",
            encoding="utf-8",
        )
        (samples_dir / "02_optional_lib.cu").write_text(
            "#include <miopen/miopen.h>\nint host_fn() { return 0; }\n",
            encoding="utf-8",
        )
        (samples_dir / "03_bad_kernel.cu").write_text(
            "__global__ void bad(float *o) { o[0] = tex2D(0, 0.5f, 0.5f); }\n",
            encoding="utf-8",
        )

        def fake_subprocess_run(cmd, **kwargs):
            if "--version" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="HIP version: 6.2.41133\n", stderr="")
            src_arg = str(cmd[-1])
            if "01_w64_hazard" in src_arg:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if "02_optional_lib" in src_arg:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="fatal error: 'miopen/miopen.h' file not found\n"
                )
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="error: use of undeclared identifier 'tex2D'\n"
            )

        monkeypatch.setattr(hipcc_bench.subprocess, "run", fake_subprocess_run)

        out_json = tmp_path / "hipcc_results.json"
        rc_ok = hipcc_bench_main(
            [
                "--samples-dir",
                str(samples_dir),
                "--archs",
                "gfx942,gfx1100",
                "--hipcc",
                "/opt/rocm/bin/hipcc",
                "--output",
                str(out_json),
                "--min-compiled",
                "1",
            ]
        )
        stdout = capsys.readouterr().out
        assert rc_ok == 0
        assert "| `gfx942` |" in stdout
        assert "| `gfx1100` |" in stdout

        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["environment"]["hipcc"] == "/opt/rocm/bin/hipcc"
        assert "HIP version" in data["environment"]["hipcc_version"]
        assert data["archs"] == ["gfx942", "gfx1100"]

        s942 = data["summary_by_arch"]["gfx942"]
        assert s942 == {
            "total_samples": 3,
            "compiled": 1,
            "missing_optional_lib": 1,
            "hipcc_error": 1,
            "silent_wave64_hazards_compiled": 1,
        }
        s1100 = data["summary_by_arch"]["gfx1100"]
        assert s1100["compiled"] == 1
        assert s1100["silent_wave64_hazards_compiled"] == 0

        # Enforces --min-compiled threshold
        rc_fail = hipcc_bench_main(
            [
                "--samples-dir",
                str(samples_dir),
                "--archs",
                "gfx942,gfx1100",
                "--hipcc",
                "/opt/rocm/bin/hipcc",
                "--output",
                str(out_json),
                "--min-compiled",
                "2",
            ]
        )
        assert rc_fail == 1

    def test_extract_error_excerpt_prioritizes_error_lines_over_warnings(self) -> None:
        noisy_stderr = (
            "kernel.hip:10:5: warning: ignoring return value of type 'hipError_t' "
            "declared with 'nodiscard' attribute [-Wunused-value]\n"
            + ("    10 | hipMalloc(&p, 16);\n" * 15)
            + "kernel.hip:42:12: error: use of undeclared identifier 'tex2D'\n"
            "    42 | float v = tex2D<float>(tex, x, y);\n"
        )
        excerpt = _extract_error_excerpt(noisy_stderr, max_chars=300)
        assert excerpt.startswith("kernel.hip:42:12: error:")
        assert "tex2D" in excerpt
        assert len(excerpt) <= 300

        fatal_stderr = (
            "a.hip:1:1: warning: unused variable\n"
            "a.hip:5:10: fatal error: 'hipblas.h' file not found\n"
        )
        fatal_excerpt = _extract_error_excerpt(fatal_stderr, max_chars=300)
        assert fatal_excerpt.startswith("a.hip:5:10: fatal error:")

        assert _extract_error_excerpt("", max_chars=300) == ""
        warn_only = "a.hip:1:1: warning: just a warning"
        assert _extract_error_excerpt(warn_only, max_chars=300) == warn_only

