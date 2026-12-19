"""Tests for the agent repair loop, budget enforcement, oscillation detection,
Gemma prompt handling, HIPIFY word boundaries, and Wave64 RAG/prompts.
"""
from __future__ import annotations

import asyncio
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from crossfire.agents.graph import run_agent
from crossfire.agents.nodes import (
    compile_node,
    diff_node,
    parse_compiler_diagnostics,
    translate_node,
)
from crossfire.agents.routing import ModelRouter
from crossfire.agents.state import initial_state
from crossfire.config import settings
from crossfire.migration import hipify_adapter
from crossfire.migration.hipify_adapter import regex_hipify
from crossfire.models.base import ModelResponse
from crossfire.models.fireworks_client import FireworksClient
from crossfire.models.vllm_client import VLLMClient
from crossfire.rag.retriever import RAGRetriever
from crossfire.schemas import (
    AnalysisResult,
    CompileResult,
    JobBudget,
    JobStatus,
    MigrationStrategy,
    ModelChoice,
    RunResult,
    VerificationLevel,
)

PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "src" / "crossfire" / "prompts"


class TestRepairLoopAndHistory:
    """Verify iteration 1+ repair context, diagnostics, and immutable history."""

    @pytest.mark.asyncio
    async def test_iteration_1_passes_translated_code_and_substituted_feedback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cuda_src = (
            "#include <cuda_runtime.h>\n"
            "__global__ void k(float* a) { a[threadIdx.x] = 1.0f; }\n"
            "int main() { float* d; cudaMalloc(&d, 4); return 0; }\n"
        )
        broken_hip = (
            "#include <hip/hip_runtime.h>\n"
            "__global__ void k(float* a) { a[threadIdx.x] = 1.0f; }\n"
            "int main() { float* d; hipMalloc(&d, 4); badCall(); return 0; }\n"
        )
        fixed_hip = (
            "#include <hip/hip_runtime.h>\n"
            "__global__ void k(float* a) { a[threadIdx.x] = 1.0f; }\n"
            "int main() { float* d; hipMalloc(&d, 4); return 0; }\n"
        )

        # Ensure translation memory cache doesn't intercept
        monkeypatch.setattr("crossfire.memory.store.get_memory", lambda: SimpleNamespace(lookup=lambda _: None, store=lambda **kw: None))
        monkeypatch.setattr(
            "crossfire.migration.hipify_adapter.hipify_file",
            AsyncMock(return_value=broken_hip),
        )
        monkeypatch.setattr(RAGRetriever, "retrieve", lambda self, *a, **kw: [])

        compile_calls = 0

        async def fake_compile(self, hip_source: str, filename: str = "translated.hip") -> CompileResult:
            nonlocal compile_calls
            compile_calls += 1
            if compile_calls == 1:
                return CompileResult(
                    success=False,
                    errors="input.hip:3:42: error: use of undeclared identifier 'badCall'",
                )
            return CompileResult(success=True, binary_path="/tmp/fake_bin")

        async def fake_run(self, binary_path: str, inputs: dict, timeout: int | None = None) -> RunResult:
            return RunResult(success=True, outputs={"val": 1.0}, exit_code=0)

        monkeypatch.setattr("crossfire.sandbox.compiler.SandboxClient.compile", fake_compile)
        monkeypatch.setattr("crossfire.sandbox.compiler.SandboxClient.run", fake_run)
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.collect_attestation",
            lambda self: {"gpu_model": "Test GPU", "stub_mode": True},
        )
        monkeypatch.setattr(
            "crossfire.agents.nodes._load_baseline_outputs",
            AsyncMock(return_value={"val": 1.0}),
        )
        monkeypatch.setattr(
            "crossfire.agents.nodes._load_baseline_inputs",
            AsyncMock(return_value={"N": 1}),
        )

        captured_messages: list[list[dict[str, str]]] = []

        async def fake_openai_create(**kwargs):
            captured_messages.append(kwargs["messages"])
            return SimpleNamespace(
                usage=SimpleNamespace(total_tokens=120),
                choices=[SimpleNamespace(message=SimpleNamespace(content=f"```cpp\n{fixed_hip}\n```"))],
            )

        vllm = VLLMClient(model="unsloth/gemma-4-12b-it", base_url="http://localhost:8001")
        monkeypatch.setattr(vllm.client.chat.completions, "create", AsyncMock(side_effect=fake_openai_create))
        monkeypatch.setattr(ModelRouter, "get_model", lambda self, choice: vllm)

        result = await run_agent(
            job_id="repair-test-1",
            cuda_source=cuda_src,
            filename="repair_test.cu",
            max_iterations=3,
        )

        assert result.status == JobStatus.DONE
        assert result.translated_code == fixed_hip.strip()
        assert len(result.iterations) == 2
        assert result.iterations[0].compile_success is False
        assert result.iterations[0].strategy == MigrationStrategy.MECHANICAL
        assert result.iterations[1].compile_success is True
        assert result.iterations[1].diff_success is True
        assert result.iterations[1].strategy == MigrationStrategy.AGENT_REPAIRED

        # Verify actual prompt sent on iteration 1+
        assert len(captured_messages) == 1
        msgs = captured_messages[0]
        assert len(msgs) == 1  # Gemma merges system into user
        assert msgs[0]["role"] == "user"
        prompt_text = msgs[0]["content"]
        assert "{{ERROR_FEEDBACK}}" not in prompt_text
        assert "{{RAG_CONTEXT}}" not in prompt_text
        assert "badCall()" in prompt_text  # previous failing translated_code
        assert "cudaMalloc" in prompt_text  # original cuda_source
        assert "use of undeclared identifier 'badCall'" in prompt_text
        assert ">>>    3 |" in prompt_text  # +/-5 line context snippet

    @pytest.mark.asyncio
    async def test_compile_and_diff_do_not_mutate_history_in_place(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        prior_record = {
            "iteration": 1,
            "model_used": "local",
            "compile_success": False,
            "run_success": False,
            "diff_success": False,
            "tokens_used": 0,
            "cost_usd": 0.0,
            "latency_ms": 0,
            "error_feedback": "err1",
            "strategy": "mechanical",
        }
        original_history = [prior_record]
        state = initial_state("hist-test", "cudaMalloc(&d, 4);")
        state["history"] = original_history
        state["iteration"] = 2
        state["translated_code"] = "hipMalloc(&d, 4);"

        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.compile",
            AsyncMock(return_value=CompileResult(success=False, errors="input.hip:1:1: error: boom")),
        )
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.collect_attestation",
            lambda self: {"gpu_model": "Test", "stub_mode": True},
        )

        compile_out = await compile_node(state)
        assert len(original_history) == 1
        assert len(compile_out["history"]) == 2
        assert compile_out["history"][1]["compile_success"] is False

        # Now check diff_node when run failed
        state["run_result"] = {"success": False, "stderr": "segfault"}
        state["compile_result"] = {"success": True}
        monkeypatch.setattr(
            "crossfire.agents.nodes._load_baseline_outputs",
            AsyncMock(return_value={"val": 1.0}),
        )
        diff_out = await diff_node(state)
        assert len(original_history) == 1
        assert len(diff_out["history"]) == 2
        assert diff_out["history"][1]["run_success"] is False
        assert diff_out["history"][1]["diff_success"] is False

    def test_parse_compiler_diagnostics_extracts_context_window(self) -> None:
        source = "\n".join(f"int line_{i} = {i};" for i in range(1, 15))
        diags = parse_compiler_diagnostics(
            "kernel.hip:8:5: error: invalid conversion",
            source_code=source,
        )
        assert len(diags) == 1
        d = diags[0]
        assert d["file"] == "kernel.hip"
        assert d["line"] == 8
        assert d["column"] == 5
        assert d["severity"] == "error"
        assert ">>>    8 | int line_8 = 8;" in d["code_snippet"]
        assert "   3 | int line_3 = 3;" in d["code_snippet"]
        assert "  13 | int line_13 = 13;" in d["code_snippet"]


class TestBudgetAndOscillation:
    """Verify JobBudget enforcement and oscillation escalation/termination."""

    @pytest.mark.asyncio
    async def test_budget_exceeded_halts_agent_cleanly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("crossfire.memory.store.get_memory", lambda: SimpleNamespace(lookup=lambda _: None, store=lambda **kw: None))
        monkeypatch.setattr(
            "crossfire.migration.hipify_adapter.hipify_file",
            AsyncMock(return_value="hip_v0();"),
        )
        monkeypatch.setattr(RAGRetriever, "retrieve", lambda self, *a, **kw: [])
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.compile",
            AsyncMock(return_value=CompileResult(success=False, errors="input.hip:1:1: error: bad")),
        )
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.collect_attestation",
            lambda self: {"gpu_model": "Test", "stub_mode": True},
        )

        llm_calls = 0

        async def fake_translate(**kwargs) -> ModelResponse:
            nonlocal llm_calls
            llm_calls += 1
            return ModelResponse(code=f"hip_v{llm_calls}();", tokens_used=50, cost_usd=0.0)

        mock_client = SimpleNamespace(translate=AsyncMock(side_effect=fake_translate))
        monkeypatch.setattr(ModelRouter, "get_model", lambda self, choice: mock_client)

        budget = JobBudget(max_attempts=5, max_model_calls=1)
        result = await run_agent(
            job_id="budget-test-1",
            cuda_source="cudaMalloc(&d, 4);",
            filename="budget.cu",
            max_iterations=5,
            budget=budget,
        )

        assert result.status == JobStatus.FAILED
        assert llm_calls == 1
        assert result.error is not None
        assert "Budget exceeded" in result.error
        assert "max_model_calls" in result.error

    @pytest.mark.asyncio
    async def test_budget_tokens_exceeded_halts_before_next_node(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("crossfire.memory.store.get_memory", lambda: SimpleNamespace(lookup=lambda _: None, store=lambda **kw: None))
        monkeypatch.setattr(
            "crossfire.migration.hipify_adapter.hipify_file",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(RAGRetriever, "retrieve", lambda self, *a, **kw: [])

        mock_client = SimpleNamespace(
            translate=AsyncMock(
                return_value=ModelResponse(code="int main() {}", tokens_used=1500, cost_usd=0.0)
            )
        )
        monkeypatch.setattr(ModelRouter, "get_model", lambda self, choice: mock_client)

        budget = JobBudget(max_attempts=5, max_generated_tokens=1000)
        result = await run_agent(
            job_id="budget-tokens-1",
            cuda_source="cudaMalloc(&d, 4);",
            filename="budget_tokens.cu",
            max_iterations=5,
            budget=budget,
        )

        assert result.status == JobStatus.FAILED
        assert result.error is not None
        assert "max_generated_tokens" in result.error

    @pytest.mark.asyncio
    async def test_budget_wall_time_exceeded_halts_cleanly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("crossfire.memory.store.get_memory", lambda: SimpleNamespace(lookup=lambda _: None, store=lambda **kw: None))
        monkeypatch.setattr(
            "crossfire.migration.hipify_adapter.hipify_file",
            AsyncMock(return_value="hip_v0();"),
        )
        monkeypatch.setattr(RAGRetriever, "retrieve", lambda self, *a, **kw: [])
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.compile",
            AsyncMock(return_value=CompileResult(success=False, errors="input.hip:1:1: error: bad")),
        )
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.collect_attestation",
            lambda self: {"gpu_model": "Test", "stub_mode": True},
        )

        ticks = iter([100.0, 100.1, 135.0, 135.1, 135.2])
        monkeypatch.setattr("crossfire.agents.graph.time.monotonic", lambda: next(ticks, 140.0))
        monkeypatch.setattr("crossfire.agents.nodes.time.monotonic", lambda: next(ticks, 140.0))

        budget = JobBudget(max_attempts=5, max_wall_time_seconds=30)
        result = await run_agent(
            job_id="budget-wall-1",
            cuda_source="cudaMalloc(&d, 4);",
            filename="budget_wall.cu",
            max_iterations=5,
            budget=budget,
        )

        assert result.status == JobStatus.FAILED
        assert result.error is not None
        assert "max_wall_time_seconds" in result.error

    @pytest.mark.asyncio
    async def test_oscillation_escalates_once_then_terminates_early(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("crossfire.memory.store.get_memory", lambda: SimpleNamespace(lookup=lambda _: None, store=lambda **kw: None))
        monkeypatch.setattr(settings, "fireworks_api_key", "test-fw-key")
        monkeypatch.setattr(
            "crossfire.migration.hipify_adapter.hipify_file",
            AsyncMock(return_value="same_broken_code();"),
        )
        monkeypatch.setattr(RAGRetriever, "retrieve", lambda self, *a, **kw: [])
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.compile",
            AsyncMock(return_value=CompileResult(success=False, errors="input.hip:1:1: error: undeclared")),
        )
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.collect_attestation",
            lambda self: {"gpu_model": "Test", "stub_mode": True},
        )

        routed_choices: list[ModelChoice] = []

        def fake_get_model(self, choice: ModelChoice):
            routed_choices.append(choice)
            return SimpleNamespace(
                translate=AsyncMock(
                    return_value=ModelResponse(
                        code="same_broken_code();",
                        tokens_used=20,
                        cost_usd=0.0,
                        model_name=choice.value,
                    )
                )
            )

        monkeypatch.setattr(ModelRouter, "get_model", fake_get_model)

        result = await run_agent(
            job_id="osc-test-1",
            cuda_source="cudaMalloc(&d, 4);",
            filename="osc.cu",
            max_iterations=5,
        )

        # Iter 0: HIPIFY produces "same_broken_code();" (hash H1)
        # Iter 1: LOCAL produces "same_broken_code();" (H1 repeated -> escalates to REMOTE)
        # Iter 2: REMOTE produces "same_broken_code();" (H1 repeated again -> terminates early)
        assert result.status == JobStatus.FAILED
        assert result.error is not None
        assert "Oscillation detected" in result.error
        assert len(result.iterations) == 3
        assert len(result.iterations) < 5
        assert routed_choices == [ModelChoice.LOCAL, ModelChoice.REMOTE]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sandbox_error",
        [
            "[STUB MODE] Sandbox container 'crossfire-sandbox' not running.",
            "Sandbox container 'crossfire-sandbox' not running.",
            "Sandbox is not available on this host.",
        ],
    )
    async def test_unavailable_sandbox_triggers_at_most_one_llm_call_after_hipify(
        self, monkeypatch: pytest.MonkeyPatch, sandbox_error: str
    ) -> None:
        monkeypatch.setattr(
            "crossfire.memory.store.get_memory",
            lambda: SimpleNamespace(lookup=lambda _: None, store=lambda **kw: None),
        )
        monkeypatch.setattr(
            "crossfire.migration.hipify_adapter.hipify_file",
            AsyncMock(return_value="// mechanical hipify\nhipMalloc(&d, 4);"),
        )
        monkeypatch.setattr(RAGRetriever, "retrieve", lambda self, *a, **kw: [])
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.compile",
            AsyncMock(return_value=CompileResult(success=False, errors=sandbox_error)),
        )
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.collect_attestation",
            lambda self: {"gpu_model": "Demo Mode (no GPU detected)", "stub_mode": True},
        )

        llm_calls: list[dict] = []

        async def fake_translate(**kwargs) -> ModelResponse:
            llm_calls.append(kwargs)
            return ModelResponse(
                code="// wave64-aware translation\n#include <hip/hip_runtime.h>\n",
                tokens_used=75,
                cost_usd=0.0,
            )

        mock_client = SimpleNamespace(translate=AsyncMock(side_effect=fake_translate))
        monkeypatch.setattr(ModelRouter, "get_model", lambda self, choice: mock_client)

        result = await run_agent(
            job_id="sandbox-unavail-hipify",
            cuda_source="cudaMalloc(&d, 4);",
            filename="unavail.cu",
            max_iterations=5,
        )

        assert len(llm_calls) == 1
        assert llm_calls[0].get("error_feedback") is None
        assert len(result.iterations) == 2
        assert result.verification_level == VerificationLevel.TRANSLATED
        assert result.translated_code is not None
        assert "wave64-aware translation" in result.translated_code
        assert result.error is None

    @pytest.mark.asyncio
    async def test_unavailable_sandbox_stops_after_one_llm_call_when_hipify_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "crossfire.memory.store.get_memory",
            lambda: SimpleNamespace(lookup=lambda _: None, store=lambda **kw: None),
        )
        monkeypatch.setattr(
            "crossfire.migration.hipify_adapter.hipify_file",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(RAGRetriever, "retrieve", lambda self, *a, **kw: [])
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.compile",
            AsyncMock(
                return_value=CompileResult(
                    success=False,
                    errors="[STUB MODE] Sandbox container 'crossfire-sandbox' not running.",
                )
            ),
        )
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.collect_attestation",
            lambda self: {"gpu_model": "Demo Mode (no GPU detected)", "stub_mode": True},
        )

        llm_calls = 0

        async def fake_translate(**kwargs) -> ModelResponse:
            nonlocal llm_calls
            llm_calls += 1
            return ModelResponse(code="__global__ void k() {}", tokens_used=40, cost_usd=0.0)

        mock_client = SimpleNamespace(translate=AsyncMock(side_effect=fake_translate))
        monkeypatch.setattr(ModelRouter, "get_model", lambda self, choice: mock_client)

        result = await run_agent(
            job_id="sandbox-unavail-llm",
            cuda_source="__global__ void k() {}",
            filename="unavail_llm.cu",
            max_iterations=5,
        )

        assert llm_calls == 1
        assert len(result.iterations) == 1
        assert result.verification_level == VerificationLevel.TRANSLATED

    @pytest.mark.asyncio
    async def test_translate_node_injects_static_audit_cdna_guidance_for_texture_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tex_cuda = (
            "#include <cuda_runtime.h>\n"
            "__global__ void sample_tex(cudaTextureObject_t tex, float* out) {\n"
            "    out[threadIdx.x] = tex2D<float>(tex, 0.5f, 0.5f);\n"
            "}\n"
        )
        state = initial_state("audit-guided-1", tex_cuda, filename="tex_kernel.cu")
        state["analysis"] = AnalysisResult(difficulty_score=0.5, kernel_count=1)

        monkeypatch.setattr(
            "crossfire.migration.hipify_adapter.hipify_file",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(RAGRetriever, "retrieve", lambda self, *a, **kw: ["// RAG base chunk"])

        seen_kwargs: list[dict] = []

        async def fake_translate(**kwargs) -> ModelResponse:
            seen_kwargs.append(kwargs)
            return ModelResponse(code="__global__ void sample_tex() {}", tokens_used=15, cost_usd=0.0)

        mock_client = SimpleNamespace(translate=AsyncMock(side_effect=fake_translate))
        monkeypatch.setattr(ModelRouter, "get_model", lambda self, choice: mock_client)

        await translate_node(state)

        assert len(seen_kwargs) == 1
        ctx = seen_kwargs[0]["rag_context"]
        assert "// RAG base chunk" in ctx
        assert "## Static Portability Audit Findings (Must Fix for CDNA)" in ctx
        assert "[CF-CDNA-001]" in ctx
        assert "line 2:" in ctx or "line 3:" in ctx
        assert "->" in ctx
        assert "__HIP_NO_IMAGE_SUPPORT == 1" in (PROMPTS_DIR / "complex_semantic.txt").read_text()


class TestModelClientsAndExtraction:
    """Verify prompt substitution, Gemma system merging, context budgeting, and code extraction."""

    @pytest.mark.asyncio
    async def test_vllm_and_fireworks_substitute_error_feedback_and_merge_gemma(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "fireworks_api_key", "fw-key")

        vllm = VLLMClient(model="unsloth/gemma-4-12b-it", base_url="http://localhost:8001")
        fw = FireworksClient(model="accounts/fireworks/models/gemma2-27b-it")

        vllm_calls: list[dict] = []
        fw_calls: list[dict] = []

        async def fake_vllm_create(**kwargs):
            vllm_calls.append(kwargs)
            return SimpleNamespace(
                usage=SimpleNamespace(total_tokens=10),
                choices=[SimpleNamespace(message=SimpleNamespace(content="```cpp\n// snippet\n```\n\n```hip\nint main() { return 0; }\n```"))],
            )

        async def fake_fw_create(**kwargs):
            fw_calls.append(kwargs)
            return SimpleNamespace(
                usage=SimpleNamespace(total_tokens=10, prompt_tokens=5, completion_tokens=5),
                choices=[SimpleNamespace(message=SimpleNamespace(content="```cpp\nint x = 1;\n```\n\n```cpp\n#include <hip/hip_runtime.h>\nint main() { return 0; }\n```"))],
            )

        monkeypatch.setattr(vllm.client.chat.completions, "create", AsyncMock(side_effect=fake_vllm_create))
        monkeypatch.setattr(fw.client.chat.completions, "create", AsyncMock(side_effect=fake_fw_create))

        vllm_resp = await vllm.translate("cudaMalloc(&a, 4);", error_feedback="missing header")
        fw_resp = await fw.translate("cudaMalloc(&a, 4);", error_feedback="missing header")

        # Largest code block extracted (not matches[0])
        assert vllm_resp.code == "int main() { return 0; }"
        assert fw_resp.code == "#include <hip/hip_runtime.h>\nint main() { return 0; }"

        # Gemma merges system into single user message & substitutes {{ERROR_FEEDBACK}}
        assert len(vllm_calls[0]["messages"]) == 1
        assert vllm_calls[0]["messages"][0]["role"] == "user"
        assert "{{ERROR_FEEDBACK}}" not in vllm_calls[0]["messages"][0]["content"]
        assert "missing header" in vllm_calls[0]["messages"][0]["content"]

        assert len(fw_calls[0]["messages"]) == 1
        assert fw_calls[0]["messages"][0]["role"] == "user"
        assert "{{ERROR_FEEDBACK}}" not in fw_calls[0]["messages"][0]["content"]
        assert "missing header" in fw_calls[0]["messages"][0]["content"]

        # Context window budgeting caps max_tokens dynamically
        huge_cuda = "float x;\n" * 3000  # ~27k chars -> ~6750 tokens
        await fw.translate(huge_cuda)
        assert fw_calls[1]["max_tokens"] < settings.fireworks_max_tokens
        assert fw_calls[1]["max_tokens"] >= 256

    @pytest.mark.asyncio
    async def test_vllm_translate_stream_merges_gemma_and_substitutes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vllm = VLLMClient(model="unsloth/gemma-4-12b-it", base_url="http://localhost:8001")
        stream_calls: list[dict] = []

        async def fake_stream_create(**kwargs):
            stream_calls.append(kwargs)

            async def _gen():
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hi"))])

            return _gen()

        monkeypatch.setattr(vllm.client.chat.completions, "create", AsyncMock(side_effect=fake_stream_create))
        tokens = [t async for t in vllm.translate_stream("cudaMalloc(&a, 4);", error_feedback="err_stream")]
        assert tokens == ["hi"]
        assert len(stream_calls[0]["messages"]) == 1
        assert stream_calls[0]["messages"][0]["role"] == "user"
        assert "{{ERROR_FEEDBACK}}" not in stream_calls[0]["messages"][0]["content"]
        assert "err_stream" in stream_calls[0]["messages"][0]["content"]


class TestHipifyAndPrompts:
    """Verify regex_hipify word boundaries, hipify-clang args/killpg, and Wave64 prompts/RAG."""

    def test_regex_hipify_word_boundaries_preserve_device_prop_t(self) -> None:
        src = "cudaDeviceProp prop1;\ncudaDeviceProp_t prop2;\ncudaMalloc(&p, 4);"
        out = regex_hipify(src)
        assert "hipDeviceProp_t_t" not in out
        assert "cudaDeviceProp" not in out
        assert "hipDeviceProp_t prop1;" in out
        assert "hipDeviceProp_t prop2;" in out
        assert "hipMalloc(&p, 4);" in out

    @pytest.mark.asyncio
    async def test_hipify_clang_no_invalid_flag_and_killpg_on_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spawned_cmds: list[tuple[tuple, dict]] = []
        killed: list[tuple[int, int]] = []
        waited = False

        class FakeProc:
            pid = 42424
            returncode = None

            async def communicate(self):
                raise TimeoutError()

            async def wait(self):
                nonlocal waited
                waited = True
                self.returncode = -9

        async def fake_exec(*args, **kwargs):
            spawned_cmds.append((args, kwargs))
            return FakeProc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
        monkeypatch.setattr(hipify_adapter.os, "killpg", lambda pid, sig: killed.append((pid, sig)))

        res = await hipify_adapter._try_hipify_clang("/opt/rocm/bin/hipify-clang", "int main(){}", "a.cu")
        assert res is None
        assert len(spawned_cmds) == 1
        cmd_args, cmd_kwargs = spawned_cmds[0]
        assert "--no-cuda-include" not in cmd_args
        assert cmd_kwargs.get("start_new_session") is True
        assert killed == [(42424, signal.SIGKILL)]
        assert waited is True

    def test_prompts_and_rag_teach_wave64_and_valid_apis(self) -> None:
        from scripts.build_rag import CURATED_CHUNKS

        for name in ("simple_syntactic.txt", "complex_semantic.txt", "debug_feedback.txt"):
            text = (PROMPTS_DIR / name).read_text()
            assert "warpSize" in text, f"{name} must teach warpSize for Wave64"
            assert "0xFFFFFFFFFFFFFFFFULL" in text, f"{name} must teach 64-bit wave masks"

        complex_text = (PROMPTS_DIR / "complex_semantic.txt").read_text()
        assert "hipResourceDesc" in complex_text
        assert "→ `HIP_RESOURCE_DESC`" not in complex_text
        assert "hipTextureDesc" in complex_text

        by_id = {c["id"]: c["text"] for c in CURATED_CHUNKS}
        warp_chunk = by_id["hip_warp_shuffle"]
        assert "warpSize / 2" in warp_chunk
        assert "0xFFFFFFFFFFFFFFFFULL" in warp_chunk
        assert "uint64_t" in warp_chunk
        assert "for (int offset = 16;" not in warp_chunk

        miopen_chunk = by_id["miopen_convolution_forward"]
        assert "miopenConvAlgoPerf_t" in miopen_chunk
        assert "workspace, workspace_size" in miopen_chunk

    def test_build_rag_honors_output_and_deduplicates_by_chunk_id(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from scripts.build_rag import CURATED_CHUNKS, build_rag_corpus

        store: dict[str, dict] = {}
        used_paths: list[str] = []

        class FakeCollection:
            def count(self) -> int:
                return len(store)

            def upsert(self, documents, metadatas, ids) -> None:
                for doc, meta, doc_id in zip(documents, metadatas, ids, strict=True):
                    store[doc_id] = {"doc": doc, "meta": meta}

            def query(self, query_texts, n_results=5):
                docs = [v["doc"] for v in list(store.values())[:n_results]]
                return {"documents": [docs]}

        class FakePersistentClient:
            def __init__(self, path: str):
                used_paths.append(path)

            def get_or_create_collection(self, **kwargs):
                return FakeCollection()

        fake_chromadb = SimpleNamespace(
            PersistentClient=FakePersistentClient,
            HttpClient=lambda **kw: None,
        )
        monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb)

        out_dir = str(tmp_path / "custom_chroma")
        build_rag_corpus(output_dir=out_dir)
        build_rag_corpus(output_dir=out_dir)

        assert used_paths == [out_dir, out_dir]
        assert len(store) == len(CURATED_CHUNKS)
        assert set(store.keys()) == {c["id"] for c in CURATED_CHUNKS}

    @pytest.mark.asyncio
    async def test_run_agent_threads_explicit_provider_to_router(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "crossfire.memory.store.get_memory",
            lambda: SimpleNamespace(lookup=lambda _: None, store=lambda **kw: None),
        )
        monkeypatch.setattr(
            "crossfire.migration.hipify_adapter.hipify_file",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(RAGRetriever, "retrieve", lambda self, *a, **kw: [])
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.compile",
            AsyncMock(return_value=CompileResult(success=True)),
        )
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.run",
            AsyncMock(return_value=RunResult(success=True, stdout="{}")),
        )
        monkeypatch.setattr(
            "crossfire.sandbox.compiler.SandboxClient.collect_attestation",
            lambda self: {"gpu_model": "Mock GPU", "stub_mode": True},
        )

        seen_providers: list[str | None] = []
        mock_client = SimpleNamespace(
            translate=AsyncMock(
                return_value=ModelResponse(code="__global__ void k() {}", tokens_used=12, cost_usd=0.0)
            )
        )

        def fake_get_model(self, choice, *, escalated=False, provider=None):
            seen_providers.append(provider)
            return mock_client

        monkeypatch.setattr(ModelRouter, "get_model", fake_get_model)

        result = await run_agent(
            job_id="explicit-provider-test",
            cuda_source="__global__ void k() {}",
            filename="k.cu",
            max_iterations=1,
            provider="openrouter",
        )
        assert seen_providers == ["openrouter"]
        assert result.translated_code == "__global__ void k() {}"

