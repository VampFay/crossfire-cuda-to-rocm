"""Contract tests for shared schemas, agent state, job budgets, and model responses."""
from __future__ import annotations

import asyncio
from dataclasses import FrozenInstanceError
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APIConnectionError
from pydantic import ValidationError
from tenacity import wait_none

from crossfire.agents.state import initial_state
from crossfire.exceptions import BudgetExceeded
from crossfire.models.base import ModelResponse
from crossfire.models.fireworks_client import FireworksClient
from crossfire.models.vllm_client import VLLMClient
from crossfire.schemas import (
    CompilerDiagnostic,
    CompileResult,
    JobBudget,
    JobStatsResponse,
    TranslateRequest,
)


class TestTranslateRequestContract:
    """Validate input length limits on TranslateRequest."""

    def test_accepts_cuda_source_up_to_limit(self) -> None:
        req = TranslateRequest(cuda_source="x" * 200_000)
        assert len(req.cuda_source) == 200_000

    def test_rejects_cuda_source_over_200k_chars(self) -> None:
        with pytest.raises(ValidationError):
            TranslateRequest(cuda_source="x" * 200_001)


class TestDiagnosticsAndStatsContract:
    """Validate CompilerDiagnostic and JobStatsResponse schemas."""

    def test_compiler_diagnostic_schema(self) -> None:
        diag = CompilerDiagnostic(
            file="kernel.hip",
            line=12,
            column=5,
            severity="error",
            message="use of undeclared identifier 'cudaMalloc'",
            code_snippet="cudaMalloc(&d_a, size);",
        )
        assert diag.severity == "error"
        assert diag.line == 12
        compile_res = CompileResult(success=False, diagnostics=[diag])
        assert len(compile_res.diagnostics) == 1

    def test_compiler_diagnostic_rejects_invalid_severity(self) -> None:
        with pytest.raises(ValidationError):
            CompilerDiagnostic(severity="fatal", message="bad")  # type: ignore[arg-type]

    def test_job_stats_response_includes_median_fields(self) -> None:
        stats = JobStatsResponse(
            total_jobs=2,
            by_status={"done": 2},
            by_verification_level={"test_verified": 2},
            storage="memory",
            median_max_error=1e-7,
            median_latency_ms=420.5,
        )
        assert stats.median_max_error == pytest.approx(1e-7)
        assert stats.median_latency_ms == pytest.approx(420.5)

        empty_stats = JobStatsResponse()
        assert empty_stats.median_max_error is None
        assert empty_stats.median_latency_ms is None


class TestAgentStateContract:
    """Validate Wave 1A AgentState fields and defaults."""

    def test_initial_state_sets_new_contract_fields(self) -> None:
        state = initial_state(job_id="job-1", cuda_source="__global__ void k() {}")
        assert state["hipified_code"] is None
        assert state["compiler_diagnostics"] == []
        assert state["attempt_hashes"] == []
        assert state["escalated"] is False


class TestJobBudgetContract:
    """Verify JobBudget.assert_available() enforces all budget limits."""

    def test_within_budget_passes(self) -> None:
        budget = JobBudget(
            max_model_calls=5,
            max_generated_tokens=10_000,
            max_wall_time_seconds=300,
            max_cost_usd=Decimal("2.50"),
        )
        budget.assert_available(
            "translate",
            {
                "attempts": 1,
                "model_calls": 4,
                "tokens": 9_999,
                "wall_time_seconds": 299,
                "cost_usd": "2.49",
            },
        )

    def test_exceeds_model_calls(self) -> None:
        budget = JobBudget(max_model_calls=3)
        with pytest.raises(BudgetExceeded, match="max_model_calls"):
            budget.assert_available("translate", {"model_calls": 3})

    def test_exceeds_generated_tokens(self) -> None:
        budget = JobBudget(max_generated_tokens=2_000)
        with pytest.raises(BudgetExceeded, match="max_generated_tokens"):
            budget.assert_available("translate", {"tokens": 2_000})
        with pytest.raises(BudgetExceeded, match="max_generated_tokens"):
            budget.assert_available("translate", {"generated_tokens": 2_500})

    def test_exceeds_wall_time(self) -> None:
        budget = JobBudget(max_wall_time_seconds=60)
        with pytest.raises(BudgetExceeded, match="max_wall_time_seconds"):
            budget.assert_available("compile", {"wall_time_seconds": 60})

    def test_exceeds_cost_usd(self) -> None:
        budget = JobBudget(max_cost_usd=Decimal("1.00"))
        with pytest.raises(BudgetExceeded, match="max_cost_usd"):
            budget.assert_available("translate", {"cost_usd": Decimal("1.00")})

        zero_budget = JobBudget(max_cost_usd=Decimal(0))
        zero_budget.assert_available("translate", {"cost_usd": 0})
        with pytest.raises(BudgetExceeded, match="max_cost_usd"):
            zero_budget.assert_available("translate", {"cost_usd": "0.01"})


class TestModelResponseContract:
    """Verify ModelResponse immutability and concurrent call isolation."""

    def test_model_response_is_frozen(self) -> None:
        resp = ModelResponse(
            code="__global__ void k() {}",
            tokens_used=42,
            cost_usd=0.01,
            used_stub=False,
            model_name="test-model",
        )
        with pytest.raises(FrozenInstanceError):
            resp.code = "mutated"  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            resp.tokens_used = 99  # type: ignore[misc]

    @pytest.mark.asyncio
    async def test_vllm_concurrent_calls_isolated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ALLOW_STUB_FALLBACK", "true")
        client = VLLMClient(model="gemma-test", base_url="http://localhost:8001")

        assert not hasattr(client, "tokens_used")
        assert not hasattr(client, "cost_usd")
        assert not hasattr(client, "used_stub")

        monkeypatch.setattr(client._call_vllm.retry, "wait", wait_none())
        dummy_req = httpx.Request("POST", "http://localhost:8001/v1/chat/completions")

        async def fake_create(**kwargs: object) -> object:
            content = kwargs["messages"][0]["content"]  # type: ignore[index]
            if "kernel_a" in content:
                await asyncio.sleep(0.02)
                return SimpleNamespace(
                    usage=SimpleNamespace(total_tokens=111),
                    choices=[SimpleNamespace(message=SimpleNamespace(content="```cpp\n// A\n```"))],
                )
            if "kernel_b" in content:
                await asyncio.sleep(0.005)
                raise APIConnectionError(request=dummy_req)
            return SimpleNamespace(
                usage=SimpleNamespace(total_tokens=222),
                choices=[SimpleNamespace(message=SimpleNamespace(content="```cpp\n// C\n```"))],
            )

        monkeypatch.setattr(client.client.chat.completions, "create", AsyncMock(side_effect=fake_create))

        resp_a, resp_b, resp_c = await asyncio.gather(
            client.translate("kernel_a();"),
            client.translate("cudaMalloc(&kernel_b, 4);"),
            client.translate("kernel_c();"),
        )

        assert resp_a == ModelResponse(
            code="// A", tokens_used=111, cost_usd=0.0, used_stub=False, model_name="gemma-test"
        )
        assert resp_b.used_stub is True
        assert resp_b.tokens_used == 0
        assert "hipMalloc" in resp_b.code
        assert resp_c == ModelResponse(
            code="// C", tokens_used=222, cost_usd=0.0, used_stub=False, model_name="gemma-test"
        )

    @pytest.mark.asyncio
    async def test_fireworks_concurrent_calls_isolated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from crossfire.config import settings

        monkeypatch.setattr(settings, "fireworks_api_key", "fw-test-key")
        client = FireworksClient(model="accounts/fireworks/models/gemma2-27b-it")

        assert not hasattr(client, "tokens_used")
        assert not hasattr(client, "cost_usd")

        async def fake_create(**kwargs: object) -> object:
            user_msg = kwargs["messages"][-1]["content"]  # type: ignore[index]
            if "first" in user_msg:
                await asyncio.sleep(0.02)
                return SimpleNamespace(
                    usage=SimpleNamespace(total_tokens=150, prompt_tokens=100, completion_tokens=50),
                    choices=[SimpleNamespace(message=SimpleNamespace(content="```cpp\n// 1\n```"))],
                )
            await asyncio.sleep(0.005)
            return SimpleNamespace(
                usage=SimpleNamespace(total_tokens=300, prompt_tokens=200, completion_tokens=100),
                choices=[SimpleNamespace(message=SimpleNamespace(content="```cpp\n// 2\n```"))],
            )

        monkeypatch.setattr(client.client.chat.completions, "create", AsyncMock(side_effect=fake_create))

        r1, r2 = await asyncio.gather(
            client.translate("first"),
            client.translate("second"),
        )

        assert r1.code == "// 1"
        assert r1.tokens_used == 150
        assert r1.cost_usd == pytest.approx(100 * 0.70 / 1_000_000 + 50 * 1.40 / 1_000_000)
        assert r1.used_stub is False
        assert r1.model_name == "accounts/fireworks/models/gemma2-27b-it"

        assert r2.code == "// 2"
        assert r2.tokens_used == 300
        assert r2.cost_usd == pytest.approx(200 * 0.70 / 1_000_000 + 100 * 1.40 / 1_000_000)
        assert r2.used_stub is False
