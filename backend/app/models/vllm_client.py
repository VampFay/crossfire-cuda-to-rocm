"""
vLLM client — for local model calls (Gemma 4 12B via vLLM).

Served via vLLM on AMD MI300X.


  1. ALLOW_STUB_FALLBACK defaults to FALSE. A regex swap is NOT a translation.
  2. Connection errors ARE retried by the @retry decorator (the local try/except
     no longer swallows them — it only catches AFTER retries are exhausted).
  3. _load_prompt raises on missing file — an empty system prompt is a bug.
  4. used_stub is returned on ModelResponse so callers can propagate it without shared state.
"""
from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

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

from app.config import settings
from app.models.base import BaseModelClient, ModelResponse

PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"


def _load_prompt(name: str) -> str:
    """Load a prompt file. Raises FileNotFoundError if missing — empty prompts are bugs."""
    path = PROMPTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt file missing: {path}")
    return path.read_text()


def context_window_for_model(model: str) -> int:
    """Return the context window size (in tokens) for a model name."""
    lower = model.lower()
    if "deepseek" in lower:
        return 16384
    return 8192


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


class VLLMClient(BaseModelClient):
    """Client for local vLLM server (OpenAI-compatible API)."""

    def __init__(self, model: str | None = None, base_url: str | None = None):
        super().__init__()
        self.model = model or settings.vllm_model
        self.base_url = base_url or settings.vllm_url
        normalized_url = self.base_url.rstrip("/")
        normalized_url = normalized_url.removesuffix("/v1")
        self.client = AsyncOpenAI(
            base_url=f"{normalized_url}/v1",
            api_key="EMPTY",
            timeout=60.0,
            max_retries=0,  # we use tenacity for retries
        )
        try:
            self._simple_prompt = _load_prompt("simple_syntactic.txt")
            self._complex_prompt = _load_prompt("complex_semantic.txt")
            self._debug_prompt = _load_prompt("debug_feedback.txt")
        except FileNotFoundError as e:
            logger.error(f"Prompt file missing: {e}. Using minimal fallback.")
            self._simple_prompt = "You are a CUDA-to-ROCm translator. Output only valid HIP C++ code."
            self._complex_prompt = self._simple_prompt
            self._debug_prompt = self._simple_prompt

    @retry(
        retry=retry_if_exception_type(
            (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def _call_vllm(
        self,
        messages: list[dict[str, str]],
    ) -> ModelResponse:
        """Internal: call vLLM with retry. Returns extracted code. Raises on exhaustion."""
        max_output = compute_output_token_budget(
            messages,
            requested_max_tokens=settings.vllm_max_tokens,
            model=self.model,
        )

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=settings.vllm_temperature,
            max_tokens=max_output,
        )

        tokens_used = 0
        if response.usage is not None:
            tokens_used = response.usage.total_tokens or 0

        if not response.choices:
            logger.warning("vLLM returned no choices")
            return ModelResponse(
                code="",
                tokens_used=tokens_used,
                cost_usd=0.0,
                used_stub=False,
                model_name=self.model,
            )

        content = response.choices[0].message.content or ""
        return ModelResponse(
            code=self._extract_code(content),
            tokens_used=tokens_used,
            cost_usd=0.0,
            used_stub=False,
            model_name=self.model,
        )

    async def translate(
        self,
        cuda_source: str,
        rag_context: str = "",
        error_feedback: str | None = None,
    ) -> ModelResponse:
        """Translate CUDA source via local vLLM server.

        Behavior:
          - Retries connection/timeout errors 3x with exponential backoff.
          - After retries exhausted: if ALLOW_STUB_FALLBACK=true (dev only),
            returns a regex-swap stub with used_stub=True on ModelResponse.
          - Otherwise re-raises — the agent loop fails visibly. We NEVER
            silently fabricate a "translation".
        """
        system_prompt = (self._debug_prompt or self._simple_prompt) if error_feedback else self._simple_prompt
        messages = build_translation_messages(
            model=self.model,
            system_prompt=system_prompt,
            cuda_source=cuda_source,
            rag_context=rag_context,
            error_feedback=error_feedback,
        )

        logger.debug(
            f"vLLM translate: model={self.model}, messages={len(messages)}, "
            f"chars={sum(len(m['content']) for m in messages)}"
        )

        try:
            model_response = await self._call_vllm(messages)
            logger.debug(
                f"vLLM response: {len(model_response.code)} chars, "
                f"{model_response.tokens_used} tokens (FREE)"
            )
            return model_response
        except (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError) as e:
            # Retries exhausted — only NOW consider stub fallback
            if self._allow_stub_fallback():
                logger.warning(
                    f"vLLM unreachable after retries ({type(e).__name__}: {e}). "
                    f"ALLOW_STUB_FALLBACK=true → STUB translator. "
                    f"THIS IS NOT A REAL MODEL TRANSLATION — result will be flagged stub_mode=True."
                )
                return ModelResponse(
                    code=self._stub_translate(cuda_source),
                    tokens_used=0,
                    cost_usd=0.0,
                    used_stub=True,
                    model_name=self.model,
                )
            logger.error(f"vLLM unreachable after retries and stub fallback disabled: {e}")
            raise

    def _allow_stub_fallback(self) -> bool:
        """Stub fallback is OFF by default. Enable explicitly for dev only."""
        return os.environ.get("ALLOW_STUB_FALLBACK", "false").lower() in ("true", "1", "yes")

    async def translate_stream(
        self,
        cuda_source: str,
        rag_context: str = "",
        error_feedback: str | None = None,
    ):
        """Stream translation tokens from vLLM. Yields token strings."""
        system_prompt = (self._debug_prompt or self._simple_prompt) if error_feedback else self._simple_prompt
        messages = build_translation_messages(
            model=self.model,
            system_prompt=system_prompt,
            cuda_source=cuda_source,
            rag_context=rag_context,
            error_feedback=error_feedback,
        )
        max_output = compute_output_token_budget(
            messages,
            requested_max_tokens=settings.vllm_max_tokens,
            model=self.model,
        )

        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=settings.vllm_temperature,
                max_tokens=max_output,
                stream=True,
                stream_options={"include_usage": True},
            )

            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError):
            if self._allow_stub_fallback():
                yield self._stub_translate(cuda_source)
            else:
                raise

    def _extract_code(self, content: str) -> str:
        """Extract the largest C++/HIP code block from markdown output."""
        return extract_code_block(content)

    def _stub_translate(self, cuda_source: str) -> str:
        """
        Stub translator — simple syntactic swaps. DEV ONLY.
        Used when vLLM is unreachable AND ALLOW_STUB_FALLBACK=true.
        The result is flagged with stub_mode=True so the UI never lies.
        """
        logger.warning("Using STUB translator (no vLLM available). Result will be flagged stub_mode=True.")
        result = cuda_source

        swaps = [
            ("cudaMalloc", "hipMalloc"),
            ("cudaFree", "hipFree"),
            ("cudaMemcpy", "hipMemcpy"),
            ("cudaDeviceSynchronize", "hipDeviceSynchronize"),
            ("cudaGetLastError", "hipGetLastError"),
            ("cudaError_t", "hipError_t"),
            ("cudaSuccess", "hipSuccess"),
            ("cudaStreamCreate", "hipStreamCreate"),
            ("cudaStreamDestroy", "hipStreamDestroy"),
            ("cudaStreamSynchronize", "hipStreamSynchronize"),
            ("cudaEventCreate", "hipEventCreate"),
            ("cudaEventRecord", "hipEventRecord"),
            ("cudaEventSynchronize", "hipEventSynchronize"),
            ("cudaEventElapsedTime", "hipEventElapsedTime"),
            ("cudaSetDevice", "hipSetDevice"),
            ("cudaGetDeviceCount", "hipGetDeviceCount"),
            ("cudaGetDeviceProperties", "hipGetDeviceProperties"),
            ("#include <cuda_runtime.h>", "#include <hip/hip_runtime.h>"),
            ("#include <cuda.h>", "#include <hip/hip_runtime.h>"),
            ("#include <cublas_v2.h>", "#include <hipblas/hipblas.h>"),
            ("cublasHandle_t", "hipblasHandle_t"),
            ("cublasCreate", "hipblasCreate"),
            ("cublasDestroy", "hipblasDestroy"),
            ("cublasSgemm", "hipblasSgemm"),
            ("cublasDgemm", "hipblasDgemm"),
            ("CUBLAS_OP_N", "HIPBLAS_OP_N"),
            ("CUBLAS_OP_T", "HIPBLAS_OP_T"),
            ("CUBLAS_OP_C", "HIPBLAS_OP_C"),
        ]

        for old, new in swaps:
            result = result.replace(old, new)

        launch_pattern = re.compile(
            r"(\w+)\s*<<<\s*([^,>]+)\s*,\s*([^,>]+)\s*(?:,\s*([^,>]+))?\s*>>>\s*\(([^)]*)\)"
        )

        def replacer(m):
            kernel = m.group(1)
            blocks = m.group(2).strip()
            threads = m.group(3).strip()
            args = m.group(5).strip()
            return f"hipLaunchKernelGGL({kernel}, dim3({blocks}), dim3({threads}), 0, 0, {args})"

        result = launch_pattern.sub(replacer, result)
        return result


# ============================================================
# Smoke test
# ============================================================

async def _smoke_test():
    """Run with: python -m app.models.vllm_client"""
    client = VLLMClient()
    result = await client.translate(
        cuda_source="""__global__ void vector_add(float* a, float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    float *a, *b, *c;
    cudaMalloc(&a, 1024 * sizeof(float));
    cudaMalloc(&b, 1024 * sizeof(float));
    cudaMalloc(&c, 1024 * sizeof(float));
    vector_add<<<4, 256>>>(a, b, c, 1024);
    cudaDeviceSynchronize();
    return 0;
}""",
    )
    print("Translation:")
    print(result.code)
    print(f"\nTokens: {result.tokens_used}, Cost: ${result.cost_usd:.4f}, Stub: {result.used_stub}")


if __name__ == "__main__":
    asyncio.run(_smoke_test())
