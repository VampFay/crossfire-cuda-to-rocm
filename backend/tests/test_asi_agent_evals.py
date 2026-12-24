"""Tests for ASI Agent Dev capabilities:
1. Failure-mode repair memory & negative-example feedback in TranslationMemory
2. Adaptive repair-loop oscillation detection & early termination
3. Per-rule & diagnostic-targeted ROCm reference prompting in debug_node
4. Non-blocking advisory pre-compile Wave64 static check before hipcc
5. Automated CI evals workflow structure
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml

from crossfire.agents.graph import (
    has_oscillation_loop,
    should_continue_after_diff,
    should_run_after_compile,
)
from crossfire.agents.nodes import (
    _compute_attempt_hash,
    _run_post_translate_static_check,
    compile_node,
    debug_node,
    diff_node,
)
from crossfire.agents.state import initial_state
from crossfire.memory.store import (
    TranslationMemory,
    hash_error_signature,
    normalize_error_signature,
)
from crossfire.rag.corpus import extract_rule_ids, get_targeted_chunks
from crossfire.schemas import CompileResult, DiffResult

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class TestFailureModeRepairMemory:
    """Verify (error_signature -> proven repair) persistence and debug_node injection."""

    def test_error_signature_normalization_ignores_paths_lines_and_hex(self) -> None:
        e1 = "/tmp/foo/kernel_a.hip:42:17: error: use of undeclared identifier 'cudaMalloc' at 0x7fff1234"
        e2 = "/var/build/kernel_b.hip:99:3: error: use of undeclared identifier 'cudaMalloc' at 0x0000abcd"
        assert normalize_error_signature(e1) == normalize_error_signature(e2)
        assert hash_error_signature(e1) == hash_error_signature(e2)

    def test_store_and_lookup_repair_by_signature_and_rule_fallback(self, tmp_path: Path) -> None:
        mem = TranslationMemory(db_path=tmp_path / "mem.db")
        err = "kernel.hip:12:5: error: [CF-W64-002] 32-bit mask 0xFFFFFFFF truncates Wave64"
        sig_hash = mem.store_repair(
            error_text=err,
            failed_snippet="uint32_t m = __ballot_sync(0xFFFFFFFF, pred);",
            repaired_snippet="uint64_t m = __ballot_sync(0xFFFFFFFFFFFFFFFFULL, pred);",
            rule_id="CF-W64-002",
            fix_notes="Use 64-bit full-wave mask on CDNA",
        )
        assert len(sig_hash) == 64

        # Exact normalized signature hit (different file/line)
        hit = mem.lookup_repair(
            "other.hip:88:1: error: [CF-W64-002] 32-bit mask 0xFFFFFFFF truncates Wave64"
        )
        assert hit is not None
        assert "0xFFFFFFFFFFFFFFFFULL" in hit["repaired_snippet"]
        assert hit["hit_count"] == 1

        # Rule-ID fallback hit when error wording differs
        fallback = mem.lookup_repair("completely different text", rule_id="CF-W64-002")
        assert fallback is not None
        assert fallback["rule_id"] == "CF-W64-002"
        assert fallback["hit_count"] == 2

        stats = mem.stats()
        assert stats["total_repair_entries"] == 1
        assert stats["total_repair_hits"] == 2

        mem.clear()
        assert mem.stats()["total_repair_entries"] == 0

    @pytest.mark.asyncio
    async def test_debug_node_injects_proven_prior_fix_and_targeted_chunks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mem = TranslationMemory(db_path=tmp_path / "debug_mem.db")
        err_msg = "kernel.hip:5:1: error: [CF-W64-002] 32-bit mask 0xFFFFFFFF in __shfl_down_sync"
        mem.store_repair(
            error_text=err_msg,
            failed_snippet="__shfl_down_sync(0xFFFFFFFF, val, offset);",
            repaired_snippet="__shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, val, offset);",
            rule_id="CF-W64-002",
            fix_notes="Wave64 64-bit mask fix",
        )
        monkeypatch.setattr("crossfire.memory.store.get_memory", lambda: mem)

        state = initial_state("dbg-mem-1", "__global__ void k() {}")
        state["compile_result"] = {"success": False, "errors": err_msg}
        state["compiler_diagnostics"] = []

        out = await debug_node(state)
        fb = out["error_feedback"]
        assert "PROVEN PRIOR FIX FROM MEMORY" in fb
        assert "0xFFFFFFFFFFFFFFFFULL" in fb
        assert "TARGETED ROCM REFERENCE:" in fb
        assert "### hip_warp_shuffle" in fb

    @pytest.mark.asyncio
    async def test_diff_node_records_repair_on_recovery(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mem = TranslationMemory(db_path=tmp_path / "diff_mem.db")
        monkeypatch.setattr("crossfire.memory.store.get_memory", lambda: mem)
        monkeypatch.setattr(
            "crossfire.agents.nodes._load_baseline_outputs",
            AsyncMock(return_value={"out": 1.0}),
        )
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.diff",
            lambda self, *a, **kw: DiffResult(
                success=True, max_abs_error=0.0, mse=0.0, threshold=1e-5
            ),
        )

        state = initial_state("diff-mem-1", "cudaMalloc(&p, 4);")
        state["compile_result"] = {"success": True}
        state["run_result"] = {"success": True, "outputs": {"out": 1.0}}
        state["translated_code"] = "hipMalloc(&p, 4);"
        state["history"] = [
            {
                "iteration": 1,
                "compile_success": False,
                "run_success": False,
                "diff_success": False,
                "error_feedback": "input.hip:1:1: error: [CF-W64-001] hardcoded warp size 32",
            }
        ]

        out = await diff_node(state)
        assert out["diff_result"]["success"] is True
        assert mem.stats()["total_repair_entries"] == 1
        saved = mem.lookup_repair("anything", rule_id="CF-W64-001")
        assert saved is not None
        assert "hipMalloc(&p, 4);" in saved["repaired_snippet"]


class TestTargetedPrompting:
    """Verify deterministic rule-ID and hipcc diagnostic chunk selection."""

    def test_extract_rule_ids_preserves_order_and_deduplicates(self) -> None:
        text = "[CF-W64-001] foo [CF-CDNA-001] bar [CF-W64-001]"
        assert extract_rule_ids(text) == ["CF-W64-001", "CF-CDNA-001"]

    def test_targeted_chunks_match_wave64_miopen_and_hipblas(self) -> None:
        w64 = get_targeted_chunks("[CF-W64-002] 32-bit mask", max_chunks=2)
        assert [c["id"] for c in w64] == ["hip_warp_shuffle"]

        miopen = get_targeted_chunks(
            "error: use of undeclared identifier 'cudnnSetTensor4dDescriptor'",
            max_chunks=2,
        )
        ids = [c["id"] for c in miopen]
        assert "miopen_tensor_descriptor" in ids
        assert len(ids) == 2

        blas = get_targeted_chunks("error: 'cublasSgemm' was not declared", max_chunks=2)
        assert blas[0]["id"] == "hipblas_sgemm"

        launch = get_targeted_chunks("error: expected expression before '<<<'", max_chunks=1)
        assert [c["id"] for c in launch] == ["hip_launch_kernel"]


class TestAdaptiveOscillationTermination:
    """Verify comment-invariant hashing and graph-level 2-cycle early stop."""

    def test_attempt_hash_ignores_comment_and_whitespace_churn(self) -> None:
        c1 = "#include <hip/hip_runtime.h>\nint main() { return 0; }\n"
        c2 = "#include <hip/hip_runtime.h>\n// retry comment\nint main() { return 0; }   \n\n"
        err = "input.hip:2:5: error: expected ';'"
        assert _compute_attempt_hash(c1, err) == _compute_attempt_hash(c2, err)

    def test_has_oscillation_loop_detects_repeat_and_two_cycle(self) -> None:
        assert has_oscillation_loop([]) is False
        assert has_oscillation_loop(["h1", "h2"]) is False
        assert has_oscillation_loop(["h1", "h1"]) is True
        assert has_oscillation_loop(["h1", "h2", "h1"]) is True

    def test_graph_edges_stop_early_when_oscillation_persists_after_escalation(self) -> None:
        state = initial_state("osc-edge-1", "int main() {}", max_iterations=6)
        state["iteration"] = 3
        state["escalated"] = True
        state["attempt_hashes"] = ["h1", "h2", "h1"]
        state["compile_result"] = {"success": False, "errors": "error: boom"}
        assert should_run_after_compile(state) == "__end__"

        state["diff_result"] = {"success": False}
        assert should_continue_after_diff(state) == "__end__"


class TestAdvisoryPreCompileStaticCheck:
    """Verify pre-compile Wave64 static check is advisory and never blocks hipcc."""

    def test_static_check_emits_advisory_hints_and_passes_clean_hip(self) -> None:
        bad_hip = (
            "#include <hip/hip_runtime.h>\n"
            "__device__ unsigned int bad(int pred) {\n"
            "    return __ballot_sync(0xFFFFFFFF, pred);\n"
            "}\n"
        )
        advisory_text, advisories = _run_post_translate_static_check(bad_hip, filename="bad.hip")
        assert advisory_text
        assert len(advisories) >= 1
        assert all(d["severity"] == "warning" for d in advisories)
        assert any("CF-W64-" in d["message"] for d in advisories)

        clean_hip = (
            "#include <hip/hip_runtime.h>\n"
            "__device__ uint64_t good(int pred) {\n"
            "    return __ballot_sync(0xFFFFFFFFFFFFFFFFULL, pred);\n"
            "}\n"
        )
        clean_err, clean_diags = _run_post_translate_static_check(clean_hip, filename="good.hip")
        assert clean_err == ""
        assert clean_diags == []

    @pytest.mark.asyncio
    async def test_compile_node_never_blocks_hipcc_on_static_advisory(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        hipcc_called = False

        async def mock_compile(self, *a, **kw):
            nonlocal hipcc_called
            hipcc_called = True
            return CompileResult(success=True, binary_path="/tmp/bin")

        monkeypatch.setattr("crossfire.sandbox.compiler.SandboxClient.compile", mock_compile)

        state = initial_state("static-advisory-1", "cuda", filename="warp.cu")
        state["iteration"] = 1
        state["translated_code"] = (
            "#include <hip/hip_runtime.h>\n"
            "__device__ unsigned int f(int p) {\n"
            "    return __ballot_sync(0xFFFFFFFF, p);\n"
            "}\n"
        )

        out = await compile_node(state)
        assert hipcc_called is True
        assert out["compile_result"]["success"] is True
        assert len(out["static_advisories"]) >= 1
        assert out["compiler_diagnostics"] == []
        assert "history" not in out

    @pytest.mark.asyncio
    async def test_debug_node_includes_static_advisories_only_on_failure(self) -> None:
        state = initial_state("static-advisory-debug-1", "cuda", filename="warp.cu")
        state["iteration"] = 1
        state["compile_result"] = {"success": True, "binary_path": "/tmp/bin"}
        state["run_result"] = {"success": True, "outputs": {}}
        state["diff_result"] = {"success": False, "max_abs_error": 1.0, "mse": 0.5, "threshold": 1e-5}
        state["static_advisories"] = [
            {
                "file": "warp.hip",
                "line": 3,
                "column": 1,
                "severity": "warning",
                "message": "[CF-W64-002] 32-bit active mask -> Use 0xFFFFFFFFFFFFFFFFULL",
            }
        ]

        out = await debug_node(state)
        feedback = out["error_feedback"]
        assert "OUTPUT MISMATCH" in feedback
        assert "ADVISORY STATIC WAVE64/CDNA HINTS" in feedback
        assert "CF-W64-002" in feedback


class TestEvalsWorkflowConfig:
    """Verify .github/workflows/evals.yml is valid YAML with required triggers and steps."""

    def test_evals_workflow_yaml_structure(self) -> None:
        wf_path = REPO_ROOT / ".github" / "workflows" / "evals.yml"
        assert wf_path.is_file()
        raw = wf_path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw)
        # PyYAML parses unquoted `on:` as boolean True
        triggers = data.get("on") or data.get(True)
        assert isinstance(triggers, dict)
        assert "schedule" in triggers
        assert "workflow_dispatch" in triggers
        assert "run_accuracy_benchmark.py" in raw
        assert "GITHUB_STEP_SUMMARY" in raw
