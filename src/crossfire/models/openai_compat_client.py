"""
Shared prompt/code-extraction helpers and generic OpenAI-compatible LLM client.

Supports OpenAI, Ollama, vLLM, Fireworks AI, OpenRouter, and Google Gemini
(via its OpenAI-compatible endpoint) with configurable base_url, api_key,
model, pricing, and Gemma system-message merging.
"""
from __future__ import annotations

import re
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, ClassVar

import httpx
from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from crossfire.config import settings
from crossfire.models.base import BaseModelClient, ModelResponse

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

_FALLBACK_PROMPT = "You are a CUDA-to-ROCm translator. Output only valid HIP C++ code."


def load_prompt(name: str, *, required: bool = False) -> str:
    """Load a prompt template from package resources with local filesystem fallback."""
    try:
        pkg_file = resources.files("crossfire").joinpath("prompts", name)
        if pkg_file.is_file():
            return pkg_file.read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, TypeError, OSError):
        pass

    path = PROMPTS_DIR / name
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Prompt file missing: {path}")
        logger.warning(f"Prompt file not found: {path}")
        return ""
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def load_translation_prompts() -> tuple[str, str, str]:
    """Load (simple, complex, debug) prompt templates with minimal fallback."""
    simple = load_prompt("simple_syntactic.txt") or _FALLBACK_PROMPT
    complex_p = load_prompt("complex_semantic.txt") or simple
    debug = load_prompt("debug_feedback.txt") or complex_p
    return simple, complex_p, debug


def context_window_for_model(model: str) -> int:
    """Return the context window size (in tokens) for a model name."""
    lower = model.lower()
    if "claude" in lower:
        return 200_000
    if "gemini" in lower:
        return 128_000
    if "gpt-4" in lower or lower.startswith(("o1", "o3", "o4")):
        return 128_000
    if "qwen" in lower:
        return 32_768
    if "deepseek" in lower:
        return 16_384
    return 8_192


def build_translation_messages(
    model: str,
    system_prompt: str,
    cuda_source: str,
    rag_context: str = "",
    error_feedback: str | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for translation, substituting templates and merging Gemma system role."""
    system = system_prompt.replace("{{RAG_CONTEXT}}", rag_context).replace(
        "{{ERROR_FEEDBACK}}", error_feedback or ""
    )
    user = f"Translate this CUDA code to ROCm/HIP:\n\n```cuda\n{cuda_source}\n```"
    if error_feedback:
        user += f"\n\nPrevious attempt failed. Fix these issues:\n```\n{error_feedback}\n```"

    if "gemma" in model.lower():
        merged_user = f"{system}\n\n---\n\n{user}" if system else user
        return [{"role": "user", "content": merged_user}]

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def compute_output_token_budget(
    messages: list[dict[str, str]],
    requested_max_tokens: int,
    model: str = "",
    context_window: int | None = None,
    min_output_tokens: int = 256,
    safety_margin: int = 100,
) -> int:
    """Calculate max output tokens dynamically so input + output fit within the context window."""
    window = context_window or context_window_for_model(model)
    input_chars = sum(len(m.get("content", "")) for m in messages)
    estimated_input_tokens = input_chars // 4
    max_output = min(requested_max_tokens, window - estimated_input_tokens - safety_margin)
    return max(max_output, min_output_tokens)


_CPP_FENCE_RE = re.compile(
    r"```(?:cpp|hip|cuda|c\+\+|cpp17|hip-cpp|rocm|c)\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_ANY_FENCE_RE = re.compile(r"```[A-Za-z0-9_+-]*\s*\n(.*?)```", re.DOTALL)


def extract_code_block(content: str) -> str:
    """Extract the largest C++/HIP fenced code block from model output."""
    cpp_matches = [m.strip() for m in _CPP_FENCE_RE.findall(content) if m.strip()]
    if cpp_matches:
        return max(cpp_matches, key=len)

    any_matches = [m.strip() for m in _ANY_FENCE_RE.findall(content) if m.strip()]
    if any_matches:
        return max(any_matches, key=len)

    return content.strip()


def normalize_openai_base_url(url: str) -> str:
    """Normalize a base URL so it ends cleanly with /v1 when no version path is present."""
    stripped = url.rstrip("/")
    if stripped.endswith(("/v1", "/openai")) or "/v1beta/" in stripped:
        return stripped
    return f"{stripped}/v1"


class OpenAICompatClient(BaseModelClient):
    """Client for any OpenAI-compatible Chat Completions provider."""

    # Per-model pricing (USD per million tokens)
    MODEL_PRICING: ClassVar[dict[str, dict[str, float]]] = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "o3-mini": {"input": 1.10, "output": 4.40},
        "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
        "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
        "accounts/fireworks/models/gemma2-27b-it": {"input": 0.70, "output": 1.40},
        "accounts/fireworks/models/deepseek-coder-v3-instruct": {"input": 0.50, "output": 1.20},
    }

    DEFAULT_PROVIDER_PRICING: ClassVar[dict[str, dict[str, float]]] = {
        "openai": {"input": 2.50, "output": 10.00},
        "gemini": {"input": 0.15, "output": 0.60},
        "fireworks": {"input": 0.70, "output": 1.40},
        "openrouter": {"input": 3.00, "output": 15.00},
        "ollama": {"input": 0.0, "output": 0.0},
        "vllm": {"input": 0.0, "output": 0.0},
    }

    SUPPORTED_PROVIDERS: ClassVar[frozenset[str]] = frozenset(
        {"openai", "ollama", "vllm", "fireworks", "openrouter", "gemini"}
    )

    def __init__(
        self,
        provider: str = "openai",
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        pricing: dict[str, float] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout: float = 60.0,
        extra_headers: dict[str, str] | None = None,
        requires_api_key: bool | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__()
        self.provider = provider.strip().lower()
        if self.provider not in self.SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported OpenAI-compatible provider {provider!r}. "
                f"Supported: {sorted(self.SUPPORTED_PROVIDERS)}"
            )

        defaults = self._provider_defaults(self.provider)
        self.model = model or defaults["model"]
        raw_base_url = base_url or defaults["base_url"]
        self.base_url = (
            normalize_openai_base_url(raw_base_url)
            if self.provider == "vllm"
            else raw_base_url.rstrip("/")
        )
        self._explicit_api_key = api_key
        self._default_api_key = defaults["fallback_api_key"]
        self.requires_api_key = (
            defaults["requires_api_key"] if requires_api_key is None else requires_api_key
        )
        self.pricing = pricing or self.MODEL_PRICING.get(
            self.model, self.DEFAULT_PROVIDER_PRICING.get(self.provider, {"input": 0.0, "output": 0.0})
        )
        self.max_tokens = max_tokens if max_tokens is not None else defaults["max_tokens"]
        self.temperature = temperature if temperature is not None else defaults["temperature"]

        resolved_key = self._resolve_api_key() or self._default_api_key or "EMPTY"
        client_kwargs: dict[str, Any] = {
            "base_url": self.base_url,
            "api_key": resolved_key,
            "timeout": timeout,
            "max_retries": 0,
        }
        if extra_headers:
            client_kwargs["default_headers"] = extra_headers
        if http_client is not None:
            client_kwargs["http_client"] = http_client

        self.client = AsyncOpenAI(**client_kwargs)
        self._simple_prompt, self._complex_prompt, self._debug_prompt = load_translation_prompts()

    @staticmethod
    def _provider_defaults(provider: str) -> dict[str, Any]:
        if provider == "ollama":
            return {
                "base_url": settings.ollama_base_url,
                "model": settings.ollama_model,
                "fallback_api_key": "ollama",
                "requires_api_key": False,
                "max_tokens": settings.ollama_max_tokens,
                "temperature": settings.ollama_temperature,
            }
        if provider == "vllm":
            return {
                "base_url": settings.vllm_url,
                "model": settings.vllm_model,
                "fallback_api_key": "EMPTY",
                "requires_api_key": False,
                "max_tokens": settings.vllm_max_tokens,
                "temperature": settings.vllm_temperature,
            }
        if provider == "fireworks":
            return {
                "base_url": "https://api.fireworks.ai/inference/v1",
                "model": settings.fireworks_model,
                "fallback_api_key": "",
                "requires_api_key": True,
                "max_tokens": settings.fireworks_max_tokens,
                "temperature": settings.fireworks_temperature,
            }
        if provider == "openrouter":
            return {
                "base_url": settings.openrouter_base_url,
                "model": settings.openrouter_model,
                "fallback_api_key": "",
                "requires_api_key": True,
                "max_tokens": settings.openai_max_tokens,
                "temperature": settings.openai_temperature,
            }
        if provider == "gemini":
            return {
                "base_url": settings.gemini_base_url,
                "model": settings.gemini_model,
                "fallback_api_key": "",
                "requires_api_key": True,
                "max_tokens": settings.gemini_max_tokens,
                "temperature": settings.openai_temperature,
            }
        return {
            "base_url": settings.openai_base_url,
            "model": settings.openai_model,
            "fallback_api_key": "",
            "requires_api_key": True,
            "max_tokens": settings.openai_max_tokens,
            "temperature": settings.openai_temperature,
        }

    def _resolve_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key
        key_map = {
            "openai": settings.openai_api_key,
            "fireworks": settings.fireworks_api_key,
            "openrouter": settings.openrouter_api_key,
            "gemini": settings.gemini_api_key,
            "ollama": self._default_api_key,
            "vllm": self._default_api_key,
        }
        return key_map.get(self.provider, "")

    @retry(
        retry=retry_if_exception_type(
            (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def _call_api(
        self,
        messages: list[dict[str, str]],
        max_output: int,
    ):
        return await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=max_output,
        )

    async def translate(
        self,
        cuda_source: str,
        rag_context: str = "",
        error_feedback: str | None = None,
    ) -> ModelResponse:
        """Translate CUDA source via an OpenAI-compatible chat completions endpoint."""
        api_key = self._resolve_api_key()
        if self.requires_api_key and not api_key:
            raise RuntimeError(
                f"{self.provider.upper()}_API_KEY not set. Cannot call {self.provider} API."
            )
        effective_key = api_key or self._default_api_key or "EMPTY"
        if getattr(self.client, "api_key", None) != effective_key:
            self.client.api_key = effective_key

        if error_feedback:
            system_prompt = self._debug_prompt or self._complex_prompt
        elif rag_context:
            system_prompt = self._complex_prompt
        else:
            system_prompt = self._simple_prompt or self._complex_prompt

        messages = build_translation_messages(
            model=self.model,
            system_prompt=system_prompt,
            cuda_source=cuda_source,
            rag_context=rag_context,
            error_feedback=error_feedback,
        )
        max_output = compute_output_token_budget(
            messages,
            requested_max_tokens=self.max_tokens,
            model=self.model,
        )

        logger.debug(
            f"{self.provider} translate: model={self.model}, messages={len(messages)}, "
            f"chars={sum(len(m['content']) for m in messages)}, max_tokens={max_output}"
        )

        response = await self._call_api(messages, max_output)

        tokens_used = 0
        cost_usd = 0.0
        if response.usage is not None:
            tokens_used = response.usage.total_tokens or 0
            prompt_tokens = getattr(response.usage, "prompt_tokens", 0) or 0
            completion_tokens = getattr(response.usage, "completion_tokens", 0) or 0
            if not tokens_used:
                tokens_used = prompt_tokens + completion_tokens
            cost_usd = (
                prompt_tokens * self.pricing.get("input", 0.0) / 1_000_000
                + completion_tokens * self.pricing.get("output", 0.0) / 1_000_000
            )

        if not response.choices:
            logger.warning(f"{self.provider} returned no choices")
            return ModelResponse(
                code="",
                tokens_used=tokens_used,
                cost_usd=cost_usd,
                used_stub=False,
                model_name=self.model,
            )

        content = response.choices[0].message.content or ""
        translated = extract_code_block(content)

        return ModelResponse(
            code=translated,
            tokens_used=tokens_used,
            cost_usd=cost_usd,
            used_stub=False,
            model_name=self.model,
        )

    async def aclose(self) -> None:
        """Close underlying async HTTP client resources."""
        await self.client.close()
