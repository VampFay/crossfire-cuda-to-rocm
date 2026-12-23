"""
Fireworks AI API client — for remote model calls (Gemma 27B, DeepSeek-Coder).

Used for hard semantic translations: cuDNN→MIOpen mapping, warp shuffle
primitives, custom kernel logic, Triton kernels.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import ClassVar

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
from crossfire.models.openai_compat_client import load_prompt
from crossfire.models.vllm_client import (
    build_translation_messages,
    compute_output_token_budget,
    extract_code_block,
)

# ============================================================
# Prompt loading
# ============================================================

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _load_prompt(name: str) -> str:
    """Load a prompt template from package resources or local prompts/."""
    return load_prompt(name)


# ============================================================
# Fireworks client
# ============================================================

class FireworksClient(BaseModelClient):
    """Client for Fireworks AI API (OpenAI-compatible)."""

    # Pricing (approximate, per million tokens)
    # Source: https://fireworks.ai/pricing
    PRICING: ClassVar[dict[str, dict[str, float]]] = {
        "accounts/fireworks/models/gemma2-27b-it": {"input": 0.70, "output": 1.40},
        "accounts/fireworks/models/deepseek-coder-v3-instruct": {"input": 0.50, "output": 1.20},
        "default": {"input": 0.70, "output": 1.40},
    }

    def __init__(self, model: str | None = None):
        super().__init__()
        self.model = model or settings.fireworks_model
        self.client = AsyncOpenAI(
            base_url="https://api.fireworks.ai/inference/v1",
            api_key=settings.fireworks_api_key,
        )
        self._simple_prompt = _load_prompt("simple_syntactic.txt")
        self._complex_prompt = _load_prompt("complex_semantic.txt")
        self._debug_prompt = _load_prompt("debug_feedback.txt")

    @retry(
        retry=retry_if_exception_type(
            (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def translate(
        self,
        cuda_source: str,
        rag_context: str = "",
        error_feedback: str | None = None,
    ) -> ModelResponse:
        """Translate CUDA source via Fireworks AI API.

        Raises:
            AuthenticationError: If API key is invalid (not retried).
            BadRequestError: If request is malformed (not retried).
            RateLimitError: If rate limited (retried up to 3 times).
            APITimeoutError/APIConnectionError: Network issues (retried).
            InternalServerError: Fireworks server error (retried).
        """
        # Validate API key before making the call
        if not settings.fireworks_api_key:
            raise RuntimeError(
                "FIREWORKS_API_KEY not set. Cannot call Fireworks AI API. "
                "Set it in .env or environment."
            )

        # Choose prompt based on whether this is a retry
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
            requested_max_tokens=settings.fireworks_max_tokens,
            model=self.model,
        )

        logger.debug(
            f"Fireworks translate: model={self.model}, messages={len(messages)}, "
            f"chars={sum(len(m['content']) for m in messages)}, max_tokens={max_output}"
        )

        # Call API
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=settings.fireworks_temperature,
            max_tokens=max_output,
        )

        tokens_used = 0
        cost_usd = 0.0
        if response.usage is not None:
            tokens_used = response.usage.total_tokens or 0
            pricing = self.PRICING.get(self.model, self.PRICING["default"])
            cost_usd = (
                (response.usage.prompt_tokens or 0) * pricing["input"] / 1_000_000
                + (response.usage.completion_tokens or 0) * pricing["output"] / 1_000_000
            )

        # Guard against empty choices (rare but possible on content-filter responses)
        if not response.choices:
            logger.warning("Fireworks returned no choices (possible content filter)")
            return ModelResponse(
                code="",
                tokens_used=tokens_used,
                cost_usd=cost_usd,
                used_stub=False,
                model_name=self.model,
            )

        content = response.choices[0].message.content or ""
        translated = self._extract_code(content)

        logger.debug(f"Fireworks response: {len(translated)} chars, {tokens_used} tokens, ${cost_usd:.4f}")
        return ModelResponse(
            code=translated,
            tokens_used=tokens_used,
            cost_usd=cost_usd,
            used_stub=False,
            model_name=self.model,
        )

    def _extract_code(self, content: str) -> str:
        """Extract the largest C++/HIP code block from markdown output."""
        return extract_code_block(content)


# ============================================================
# Smoke test
# ============================================================

    async def aclose(self) -> None:
        """Close the underlying AsyncOpenAI HTTP client."""
        close_fn = getattr(self.client, "close", None)
        if callable(close_fn):
            await close_fn()


async def _smoke_test():
    """Quick smoke test — run with: python -m app.models.fireworks_client"""
    if not settings.fireworks_api_key:
        print("FIREWORKS_API_KEY not set, skipping smoke test")
        return

    client = FireworksClient()
    result = await client.translate(
        cuda_source="""__global__ void vector_add(float* a, float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}""",
    )
    print("Translation:")
    print(result.code)
    print(f"\nTokens: {result.tokens_used}, Cost: ${result.cost_usd:.4f}")


if __name__ == "__main__":
    asyncio.run(_smoke_test())
