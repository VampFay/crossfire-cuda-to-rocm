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
