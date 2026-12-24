"""Base model client interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self, TypeVar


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

    async def aclose(self) -> None:
        """Close underlying network resources (no-op by default)."""
        return

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()


_ClientT = TypeVar("_ClientT", bound=Any)


@asynccontextmanager
async def managed_client(client: _ClientT) -> AsyncIterator[_ClientT]:
    """Use ``client`` as an async context manager, falling back to ``aclose()`` for duck-typed mocks."""
    if hasattr(client, "__aenter__") and hasattr(client, "__aexit__"):
        async with client as managed:
            yield managed
        return
    try:
        yield client
    finally:
        aclose = getattr(client, "aclose", None)
        if callable(aclose):
            await aclose()
