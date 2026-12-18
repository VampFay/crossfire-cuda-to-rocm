"""Tests for AnthropicClient, OpenAICompatClient, and ProviderRegistry."""
from __future__ import annotations

import json
from dataclasses import FrozenInstanceError

import httpx
import pytest
from tenacity import wait_none

from crossfire.config import settings
from crossfire.models import (
    AnthropicClient,
    BaseModelClient,
    FireworksClient,
    OpenAICompatClient,
    ProviderRegistry,
    VLLMClient,
)


class TestAnthropicClient:
    """Mock HTTP transport tests for AnthropicClient."""

    @pytest.mark.asyncio
    async def test_headers_prompt_caching_and_accounting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant-test-123")
        captured: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured.append(
                {
                    "url": str(request.url),
                    "headers": dict(request.headers),
                    "body": body,
                }
            )
            return httpx.Response(
                200,
                json={
                    "id": "msg_123",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "```cpp\n// short\n```\n\n"
                                "```hip\n#include <hip/hip_runtime.h>\n"
                                "__global__ void k() {}\n```"
                            ),
                        }
                    ],
                    "usage": {
                        "input_tokens": 1000,
                        "output_tokens": 200,
                        "cache_creation_input_tokens": 400,
                        "cache_read_input_tokens": 600,
                    },
                },
            )

        transport = httpx.MockTransport(handler)
        client = AnthropicClient(model="claude-sonnet-4-6", transport=transport)
        try:
            resp = await client.translate(
                cuda_source="__global__ void k() {}",
                rag_context="Use hipLaunchKernelGGL for kernel launches.",
            )
        finally:
            await client.aclose()

        assert len(captured) == 1
        req = captured[0]
        assert req["url"] == "https://api.anthropic.com/v1/messages"
        assert req["headers"]["x-api-key"] == "sk-ant-test-123"
        assert req["headers"]["anthropic-version"] == "2023-06-01"

        # System prompt + RAG block must both carry ephemeral cache_control
        system_blocks = req["body"]["system"]
        assert len(system_blocks) == 2
        assert system_blocks[0]["type"] == "text"
        assert system_blocks[0]["cache_control"] == {"type": "ephemeral"}
        assert "Use hipLaunchKernelGGL" in system_blocks[1]["text"]
        assert system_blocks[1]["cache_control"] == {"type": "ephemeral"}

        # Largest HIP/C++ block extracted
        assert resp.code == "#include <hip/hip_runtime.h>\n__global__ void k() {}"
        assert resp.used_stub is False
        assert resp.model_name == "claude-sonnet-4-6"

        # Token and cost accounting: 1000 + 400 + 600 + 200 = 2200
        assert resp.tokens_used == 2200
        expected_cost = (
            1000 * 3.00 / 1_000_000
            + 400 * 3.75 / 1_000_000
            + 600 * 0.30 / 1_000_000
            + 200 * 15.00 / 1_000_000
        )
        assert resp.cost_usd == pytest.approx(expected_cost)

        # Immutable ModelResponse
        with pytest.raises(FrozenInstanceError):
            resp.code = "mutated"  # type: ignore[misc]

    @pytest.mark.asyncio
    async def test_missing_api_key_raises_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "anthropic_api_key", "")
        client = AnthropicClient()
        try:
            with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY not set"):
                await client.translate("__global__ void k() {}")
        finally:
            await client.aclose()

    @pytest.mark.asyncio
    async def test_retries_transient_429_and_succeeds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant-retry")
        attempts = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(429, json={"error": {"type": "rate_limit_error"}})
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "```cpp\nint ok = 1;\n```"}],
                    "usage": {"input_tokens": 100, "output_tokens": 50},
                },
            )

        client = AnthropicClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(client._post_messages.retry, "wait", wait_none())
        try:
            resp = await client.translate("__global__ void k() {}")
        finally:
            await client.aclose()

        assert attempts == 2
        assert resp.code == "int ok = 1;"
        assert resp.tokens_used == 150

    @pytest.mark.asyncio
    async def test_401_not_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "anthropic_api_key", "bad-key")
        attempts = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(401, json={"error": {"message": "invalid x-api-key"}})

        client = AnthropicClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(client._post_messages.retry, "wait", wait_none())
        try:
            with pytest.raises(httpx.HTTPStatusError):
                await client.translate("__global__ void k() {}")
        finally:
            await client.aclose()

        assert attempts == 1

    @pytest.mark.asyncio
    async def test_repair_calls_keep_cached_system_blocks_byte_identical(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant-cache-test")
        seen_bodies: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "```cpp\n__global__ void k() {}\n```"}],
                    "usage": {"input_tokens": 200, "output_tokens": 20, "cache_read_input_tokens": 1800},
                },
            )

        client = AnthropicClient(transport=httpx.MockTransport(handler))
        try:
            await client.translate(
                cuda_source="__global__ void k() {}",
                rag_context="Use warpSize for Wave64.",
                error_feedback="error: use of undeclared identifier 'cudaMalloc' at line 4",
            )
            await client.translate(
                cuda_source="__global__ void k() {}",
                rag_context="Use warpSize for Wave64.",
                error_feedback="error: expected ';' after expression at line 19",
            )
        finally:
            await client.aclose()

        assert len(seen_bodies) == 2
        sys_1 = json.dumps(seen_bodies[0]["system"], sort_keys=True)
        sys_2 = json.dumps(seen_bodies[1]["system"], sort_keys=True)
        assert sys_1 == sys_2
        assert "undeclared identifier" not in sys_1
        assert "expected ';'" not in sys_2
        assert "undeclared identifier" in seen_bodies[0]["messages"][0]["content"]
        assert "expected ';'" in seen_bodies[1]["messages"][0]["content"]


class TestOpenAICompatClient:
    """Tests for OpenAICompatClient across providers and Gemma system merging."""

    @pytest.mark.asyncio
    async def test_gemma_merges_system_and_non_gemma_keeps_system(self) -> None:
        seen_payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completions",
                    "created": 1,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "```cpp\nint x = 0;\n```"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            gemma_client = OpenAICompatClient(
                provider="ollama",
                model="gemma3:27b",
                base_url="http://localhost:11434/v1",
                http_client=http_client,
            )
            qwen_client = OpenAICompatClient(
                provider="openai",
                model="gpt-4o",
                api_key="sk-openai-test",
                pricing={"input": 2.50, "output": 10.00},
                http_client=http_client,
            )

            r_gemma = await gemma_client.translate("cudaMalloc(&a, 4);")
            r_openai = await qwen_client.translate("cudaMalloc(&a, 4);")

        assert len(seen_payloads[0]["messages"]) == 1
        assert seen_payloads[0]["messages"][0]["role"] == "user"
        assert r_gemma.cost_usd == 0.0
        assert r_gemma.model_name == "gemma3:27b"

        assert len(seen_payloads[1]["messages"]) == 2
        assert seen_payloads[1]["messages"][0]["role"] == "system"
        assert seen_payloads[1]["messages"][1]["role"] == "user"
        assert r_openai.tokens_used == 150
        assert r_openai.cost_usd == pytest.approx(100 * 2.50 / 1_000_000 + 50 * 10.00 / 1_000_000)

    @pytest.mark.parametrize(
        ("provider", "expected_base_url", "expected_model"),
        [
            ("openai", "https://api.openai.com/v1", "gpt-4o"),
            ("ollama", "http://localhost:11434/v1", "qwen2.5-coder:14b"),
            ("vllm", "http://localhost:8001/v1", "unsloth/gemma-4-12b-it"),
            ("fireworks", "https://api.fireworks.ai/inference/v1", "accounts/fireworks/models/gemma2-27b-it"),
            ("openrouter", "https://openrouter.ai/api/v1", "anthropic/claude-sonnet-4-6"),
            ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash"),
        ],
    )
    def test_provider_defaults(
        self,
        provider: str,
        expected_base_url: str,
        expected_model: str,
    ) -> None:
        client = OpenAICompatClient(provider=provider)
        assert client.base_url == expected_base_url
        assert client.model == expected_model

    def test_gemini_default_max_tokens_accounts_for_thinking_budget(self) -> None:
        assert settings.gemini_max_tokens == 8192
        client = OpenAICompatClient(provider="gemini")
        assert client.max_tokens == 8192


class TestProviderRegistry:
    """Tests for ProviderRegistry resolution and factory behavior."""

    def test_explicit_provider_resolution_and_client_types(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "anthropic_model", "claude-sonnet-4-6")
        registry = ProviderRegistry()

        assert isinstance(registry.get_client("anthropic"), AnthropicClient)
        assert registry.get_client("anthropic").model == "claude-sonnet-4-6"
        assert isinstance(registry.get_client("fireworks"), FireworksClient)
        assert isinstance(registry.get_client("vllm"), VLLMClient)

        for p in ("openai", "ollama", "gemini", "openrouter"):
            client = registry.get_client(p)
            assert isinstance(client, BaseModelClient)
            assert isinstance(client, OpenAICompatClient)
            assert client.provider == p

    def test_custom_anthropic_model_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "anthropic_model", "claude-opus-4-6")
        registry = ProviderRegistry()
        client = registry.get_client("anthropic")
        assert isinstance(client, AnthropicClient)
        assert client.model == "claude-opus-4-6"

        explicit = registry.get_client("anthropic", model="claude-haiku-4-5")
        assert explicit.model == "claude-haiku-4-5"

    def test_auto_resolution_priority_and_available_providers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "crossfire_provider", "auto")
        monkeypatch.setattr(settings, "anthropic_api_key", "")
        monkeypatch.setattr(settings, "fireworks_api_key", "")
        monkeypatch.setattr(settings, "openai_api_key", "")
        monkeypatch.setattr(settings, "gemini_api_key", "")
        monkeypatch.setattr(settings, "openrouter_api_key", "")
        monkeypatch.setattr(settings, "vllm_url", "http://localhost:8001")
        monkeypatch.setattr(settings, "ollama_base_url", "http://localhost:11434/v1")

        registry = ProviderRegistry()
        assert registry.available_providers() == ["vllm", "ollama"]
        assert registry.resolve_provider("auto") == "vllm"

        monkeypatch.setattr(settings, "gemini_api_key", "gem-key")
        assert registry.resolve_provider("auto") == "gemini"

        monkeypatch.setattr(settings, "openai_api_key", "sk-openai")
        assert registry.resolve_provider("auto") == "openai"

        monkeypatch.setattr(settings, "fireworks_api_key", "fw-key")
        assert registry.resolve_provider("auto") == "fireworks"

        monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant")
        assert registry.resolve_provider("auto") == "anthropic"
        assert "anthropic" in registry.available_providers()

    def test_crossfire_provider_setting_overrides_auto(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "crossfire_provider", "ollama")
        monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant")
        registry = ProviderRegistry()
        assert registry.resolve_provider("auto") == "ollama"
        assert registry.resolve_provider(None) == "ollama"
        # Explicit argument still overrides CROSSFIRE_PROVIDER
        assert registry.resolve_provider("gemini") == "gemini"

    def test_unknown_provider_raises_value_error(self) -> None:
        registry = ProviderRegistry()
        with pytest.raises(ValueError, match="Unknown provider"):
            registry.resolve_provider("nonexistent")
