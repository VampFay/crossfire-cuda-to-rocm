"""
Routing logic — decides which model to use (local vs. remote).

ModelRouter is a singleton: model clients are created once and reused
across all translations, enabling HTTP connection pooling.
"""
from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Self

from loguru import logger

from app.config import settings
from app.models import FireworksClient, VLLMClient
from app.schemas import AnalysisResult, ModelChoice


class ModelRouter:
    """Singleton router that caches model clients for connection reuse."""

    _instance: ModelRouter | None = None
    _lock = threading.Lock()

    def __new__(cls) -> Self:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._local_model: VLLMClient | None = None
        self._local_loop_id: int | None = None
        self._remote_model: FireworksClient | None = None
        self._remote_loop_id: int | None = None
        self._initialized = True

    def reset_counters(self) -> None:
        """Deprecated no-op retained for callers like routers/stream.py.

        Per-call token/cost/stub metrics are returned on immutable ModelResponse
        instances rather than stored on singleton clients.
        """
        return

    def route(
        self,
        analysis: AnalysisResult,
        force_remote: bool = False,
    ) -> ModelChoice:
        """Decide which model to use based on difficulty score and config.

        IMPORTANT: If Fireworks API key is not configured, ALWAYS fall back to
        LOCAL — never route to REMOTE when it can't work.
        """
        # Check if remote is even available
        remote_available = bool(settings.fireworks_api_key)

        if force_remote and remote_available:
            logger.debug("Routing: forced to REMOTE (available)")
            return ModelChoice.REMOTE
        elif force_remote and not remote_available:
            logger.warning("Routing: force_remote=True but Fireworks not configured — using LOCAL")

        if not remote_available:
            # Remote not configured — always use local (HIPIFY + vLLM)
            logger.debug(f"Routing: LOCAL (remote not configured, difficulty={analysis.difficulty_score:.2f})")
            return ModelChoice.LOCAL

        from app.schemas import TranslationPattern
        hard_patterns = {
            TranslationPattern.CUDNN,
            TranslationPattern.TRITON,
            TranslationPattern.WARP_SHUFFLE,
        }
        if hard_patterns & set(analysis.patterns):
            logger.debug(f"Routing: REMOTE (hard patterns: {hard_patterns & set(analysis.patterns)})")
            return ModelChoice.REMOTE

        if analysis.difficulty_score >= settings.agent_routing_threshold:
            logger.debug(f"Routing: REMOTE (difficulty {analysis.difficulty_score:.2f} >= {settings.agent_routing_threshold})")
            return ModelChoice.REMOTE

        logger.debug(f"Routing: LOCAL (difficulty {analysis.difficulty_score:.2f} < {settings.agent_routing_threshold})")
        return ModelChoice.LOCAL

    def get_model(self, choice: ModelChoice):
        """Get the cached model client for the given choice (rebuilt if event loop changed)."""
        try:
            loop_id: int | None = id(asyncio.get_running_loop())
        except RuntimeError:
            loop_id = None

        if choice == ModelChoice.LOCAL:
            if self._local_model is None or (loop_id is not None and self._local_loop_id != loop_id):
                self._local_model = VLLMClient()
                self._local_loop_id = loop_id
            return self._local_model
        elif choice == ModelChoice.REMOTE:
            if self._remote_model is None or (loop_id is not None and self._remote_loop_id != loop_id):
                self._remote_model = FireworksClient()
                self._remote_loop_id = loop_id
            return self._remote_model
        else:
            raise ValueError(f"Unknown model choice: {choice}")

    async def close(self):
        """Close model client connections. Call on app shutdown."""
        self._local_model = None
        self._local_loop_id = None
        self._remote_model = None
        self._remote_loop_id = None
        logger.info("Model clients cleared")
