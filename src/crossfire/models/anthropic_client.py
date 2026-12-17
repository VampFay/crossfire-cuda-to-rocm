"""
Anthropic Messages API client — direct httpx implementation (no anthropic SDK dependency).

Supports prompt caching via cache_control={"type": "ephemeral"} on the system prompt
and RAG context block, plus accurate input/output/cache token and cost accounting.
"""
from __future__ import annotations

import re
from typing import Any, ClassVar

import httpx
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from crossfire.config import settings
from crossfire.models.base import BaseModelClient, ModelResponse
from crossfire.models.openai_compat_client import (
    extract_code_block,
    load_translation_prompts,
)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 529})
_RAG_SECTION_RE = re.compile(r"\n*## RAG Context\b.*$", re.DOTALL)
_ERROR_SECTION_RE = re.compile(
    r"\n*## Previous Errors\b.*?\{\{ERROR_FEEDBACK\}\}\s*```\s*",
    re.DOTALL,
)


def _is_retryable_httpx_error(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRYABLE_STATUS_CODES
    return False


def _normalize_messages_url(base_url: str) -> str:
    stripped = base_url.rstrip("/")
    if stripped.endswith("/messages"):
        return stripped
    if stripped.endswith("/v1"):
        return f"{stripped}/messages"
    return f"{stripped}/v1/messages"


class AnthropicClient(BaseModelClient):
    """Client for the Anthropic Messages API using httpx.AsyncClient."""

    DEFAULT_BASE_URL: ClassVar[str] = "https://api.anthropic.com/v1/messages"
    ANTHROPIC_VERSION: ClassVar[str] = "2023-06-01"

    # Pricing in USD per million tokens
    PRICING: ClassVar[dict[str, dict[str, float]]] = {
        "claude-sonnet-4-6": {
            "input": 3.00,
            "output": 15.00,
            "cache_write": 3.75,
            "cache_read": 0.30,
        },
        "claude-sonnet-4-5": {
            "input": 3.00,
            "output": 15.00,
            "cache_write": 3.75,
            "cache_read": 0.30,
        },
        "claude-opus-4-6": {
            "input": 15.00,
            "output": 75.00,
            "cache_write": 18.75,
            "cache_read": 1.50,
        },
        "claude-opus-4-5": {
            "input": 15.00,
            "output": 75.00,
            "cache_write": 18.75,
            "cache_read": 1.50,
        },
        "claude-haiku-4-5": {
            "input": 0.80,
            "output": 4.00,
            "cache_write": 1.00,
            "cache_read": 0.08,
        },
        "default": {
            "input": 3.00,
            "output": 15.00,
            "cache_write": 3.75,
            "cache_read": 0.30,
        },
    }

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__()
        self.model = model or settings.anthropic_model
        self._explicit_api_key = api_key
        self.base_url = _normalize_messages_url(base_url or self.DEFAULT_BASE_URL)
        self.max_tokens = max_tokens if max_tokens is not None else settings.anthropic_max_tokens
        self.temperature = temperature if temperature is not None else settings.anthropic_temperature
        self._owns_client = http_client is None
        if http_client is not None:
            self.client = http_client
        elif transport is not None:
            self.client = httpx.AsyncClient(timeout=timeout, transport=transport)
        else:
            self.client = httpx.AsyncClient(timeout=timeout)
        self._simple_prompt, self._complex_prompt, self._debug_prompt = load_translation_prompts()

    def _resolve_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key
        return settings.anthropic_api_key

    def _pricing_for_model(self) -> dict[str, float]:
        if self.model in self.PRICING:
            return self.PRICING[self.model]
        lower = self.model.lower()
        for prefix, prices in self.PRICING.items():
            if prefix != "default" and lower.startswith(prefix):
                return prices
        return self.PRICING["default"]

    def _build_system_blocks(
        self,
        rag_context: str,
        is_repair: bool,
    ) -> list[dict[str, Any]]:
        if is_repair:
            raw_prompt = self._debug_prompt or self._complex_prompt
        elif rag_context:
            raw_prompt = self._complex_prompt
        else:
            raw_prompt = self._simple_prompt or self._complex_prompt

        # Keep base_system 100% static so Anthropic prompt caching hits cache_read
        # on every repair iteration; error_feedback is placed solely in the user message.
        base_system = _RAG_SECTION_RE.sub("", raw_prompt).replace("{{RAG_CONTEXT}}", "")
        base_system = _ERROR_SECTION_RE.sub("\n\n", base_system)
        base_system = base_system.replace("{{ERROR_FEEDBACK}}", "").strip()

        blocks: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": base_system,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        if rag_context.strip():
            blocks.append(
                {
                    "type": "text",
                    "text": f"## RAG Context\n\n{rag_context.strip()}",
                    "cache_control": {"type": "ephemeral"},
                }
            )
        return blocks

    def _build_user_message(
        self,
        cuda_source: str,
        error_feedback: str | None,
    ) -> str:
        user = f"Translate this CUDA code to ROCm/HIP:\n\n```cuda\n{cuda_source}\n```"
        if error_feedback:
            user += f"\n\nPrevious attempt failed. Fix these issues:\n```\n{error_feedback}\n```"
        return user

    @retry(
        retry=retry_if_exception(_is_retryable_httpx_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def _post_messages(
        self,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        response = await self.client.post(
            self.base_url,
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        return response.json()

    async def translate(
        self,
        cuda_source: str,
        rag_context: str = "",
        error_feedback: str | None = None,
    ) -> ModelResponse:
        """Translate CUDA source via the Anthropic Messages API."""
        api_key = self._resolve_api_key()
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Cannot call Anthropic API. "
                "Set it in .env or environment."
            )

        system_blocks = self._build_system_blocks(rag_context, bool(error_feedback))
        user_content = self._build_user_message(cuda_source, error_feedback)

        headers = {
            "x-api-key": api_key,
            "anthropic-version": self.ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": system_blocks,
            "messages": [{"role": "user", "content": user_content}],
        }

        logger.debug(
            f"Anthropic translate: model={self.model}, system_blocks={len(system_blocks)}, "
            f"max_tokens={self.max_tokens}"
        )

        data = await self._post_messages(headers, payload)

        usage = data.get("usage") or {}
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        cache_creation_tokens = int(usage.get("cache_creation_input_tokens") or 0)
        cache_read_tokens = int(usage.get("cache_read_input_tokens") or 0)

        tokens_used = (
            input_tokens + cache_creation_tokens + cache_read_tokens + output_tokens
        )
        pricing = self._pricing_for_model()
        cost_usd = (
            input_tokens * pricing["input"] / 1_000_000
            + cache_creation_tokens * pricing["cache_write"] / 1_000_000
            + cache_read_tokens * pricing["cache_read"] / 1_000_000
            + output_tokens * pricing["output"] / 1_000_000
        )

        content_blocks = data.get("content") or []
        raw_text = "".join(
            block.get("text", "")
            for block in content_blocks
            if isinstance(block, dict) and block.get("type", "text") == "text"
        )
        translated = extract_code_block(raw_text) if raw_text else ""

        logger.debug(
            f"Anthropic response: {len(translated)} chars, {tokens_used} tokens, "
            f"${cost_usd:.4f} (cache_read={cache_read_tokens}, cache_write={cache_creation_tokens})"
        )
        return ModelResponse(
            code=translated,
            tokens_used=tokens_used,
            cost_usd=cost_usd,
            used_stub=False,
            model_name=self.model,
        )

    async def aclose(self) -> None:
        """Close underlying httpx.AsyncClient if owned by this instance."""
        if self._owns_client:
            await self.client.aclose()
