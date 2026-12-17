"""Base model client interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelResponse:
    """Immutable response returned by a single model translation call."""

    code: str
    tokens_used: int = 0
    cost_usd: float = 0.0
    used_stub: bool = False
    model_name: str = ""


class BaseModelClient(ABC):
    """Abstract base class for LLM clients."""

    @abstractmethod
    async def translate(
        self,
        cuda_source: str,
        rag_context: str = "",
        error_feedback: str | None = None,
    ) -> ModelResponse:
        """Translate CUDA source to ROCm.

        Args:
            cuda_source: CUDA source code.
            rag_context: Retrieved ROCm docs to inject as context.
            error_feedback: If retrying, the error feedback from previous iteration.

        Returns:
            Immutable ModelResponse containing translated code and call metadata.
        """
        ...
