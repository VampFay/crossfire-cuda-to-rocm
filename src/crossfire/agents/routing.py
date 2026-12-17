"""
Routing logic — decides which model/provider to use (local vs. remote).

ModelRouter is a singleton: model clients are created once per (provider, model,
event loop) and reused across all translations, enabling HTTP connection pooling.
"""
from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Self

from loguru import logger

from crossfire.config import settings
from crossfire.models import BaseModelClient, ProviderRegistry
from crossfire.schemas import AnalysisResult, ModelChoice


def _effective_model_for_provider(provider: str) -> str:
    """Return the currently configured model name for a provider (for cache keying)."""
    model_map = {
        "anthropic": settings.anthropic_model,
        "fireworks": settings.fireworks_model,
        "openai": settings.openai_model,
        "gemini": settings.gemini_model,
        "openrouter": settings.openrouter_model,
        "ollama": settings.ollama_model,
        "vllm": settings.vllm_model,
    }
    return model_map.get(provider, "")


class ModelRouter:
    """Singleton router that resolves providers and caches model clients for connection reuse."""

    _instance: ModelRouter | None = None
    _lock = threading.Lock()

    def __new__(cls) -> Self:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._registry = ProviderRegistry()
        self._clients: dict[tuple[ModelChoice, str, str, int | None], BaseModelClient] = {}
        self._local_model: BaseModelClient | None = None
        self._local_loop_id: int | None = None
        self._remote_model: BaseModelClient | None = None
        self._remote_loop_id: int | None = None
        self._initialized = True

    def reset_counters(self) -> None:
        """Deprecated no-op retained for callers like routers/stream.py.

        Per-call token/cost/stub metrics are returned on immutable ModelResponse
        instances rather than stored on singleton clients.
        """
        return

    def _has_remote_provider(self) -> bool:
        """Return True when at least one remote/escalation provider is usable."""
        configured = (settings.crossfire_provider or "auto").strip().lower()
        escalation = (settings.crossfire_escalation_provider or "").strip().lower()
        if escalation and escalation != "auto" and self._registry.is_provider_configured(escalation):
            return True
        if configured in self._registry.REMOTE_PROVIDERS and self._registry.is_provider_configured(configured):
            return True
        return bool(self._registry.available_remote_providers())

    def resolve_provider_for_choice(
        self,
        choice: ModelChoice,
        *,
        escalated: bool = False,
        provider: str | None = None,
    ) -> str:
        """Determine which concrete provider backs ModelChoice.LOCAL or ModelChoice.REMOTE."""
        if provider is not None and provider.strip() and provider.strip().lower() != "auto":
            return self._registry.resolve_provider(provider)

        configured = (settings.crossfire_provider or "auto").strip().lower()
        escalation = (settings.crossfire_escalation_provider or "").strip().lower()

        if choice == ModelChoice.LOCAL:
            if configured in self._registry.LOCAL_PROVIDERS:
                return configured
            return "vllm"

        if choice == ModelChoice.REMOTE:
            if escalated and escalation and escalation != "auto":
                return self._registry.resolve_provider(escalation)
            if configured in self._registry.REMOTE_PROVIDERS and self._registry.is_provider_configured(configured):
                return configured
            if (
                escalation
                and escalation != "auto"
                and (
                    self._registry.is_provider_configured(escalation)
                    or not self._registry.available_remote_providers()
                )
            ):
                return self._registry.resolve_provider(escalation)
            remote_available = self._registry.available_remote_providers()
            if remote_available:
                return remote_available[0]
            if configured in self._registry.REMOTE_PROVIDERS:
                return configured
            return "fireworks"

        raise ValueError(f"Unknown model choice: {choice}")

    def route(
        self,
        analysis: AnalysisResult,
        force_remote: bool = False,
        *,
        escalated: bool = False,
    ) -> ModelChoice:
        """Decide which model tier to use based on difficulty, config, and escalation state.

        IMPORTANT: If no remote provider is configured, ALWAYS fall back to LOCAL —
        never route to REMOTE when it can't work.
        """
        configured = (settings.crossfire_provider or "auto").strip().lower()
        remote_available = self._has_remote_provider()

        if configured in self._registry.REMOTE_PROVIDERS:
            if self._registry.is_provider_configured(configured):
                logger.debug(f"Routing: REMOTE (CROSSFIRE_PROVIDER={configured})")
                return ModelChoice.REMOTE
            if remote_available:
                logger.warning(
                    f"Routing: CROSSFIRE_PROVIDER={configured} not configured — "
                    "falling back to available remote provider"
                )
                return ModelChoice.REMOTE
            logger.warning(
                f"Routing: CROSSFIRE_PROVIDER={configured} not configured and no remote "
                "provider available — using LOCAL"
            )
            return ModelChoice.LOCAL

        if escalated and remote_available:
            logger.debug("Routing: escalated to REMOTE")
            return ModelChoice.REMOTE

        if force_remote and remote_available:
            logger.debug("Routing: forced to REMOTE (available)")
            return ModelChoice.REMOTE
        if force_remote and not remote_available:
            logger.warning("Routing: force_remote=True but no remote provider configured — using LOCAL")

        if not remote_available:
            logger.debug(
                f"Routing: LOCAL (remote not configured, difficulty={analysis.difficulty_score:.2f})"
            )
            return ModelChoice.LOCAL

        from crossfire.schemas import TranslationPattern

        hard_patterns = {
            TranslationPattern.CUDNN,
            TranslationPattern.TRITON,
            TranslationPattern.WARP_SHUFFLE,
        }
        if hard_patterns & set(analysis.patterns):
            logger.debug(f"Routing: REMOTE (hard patterns: {hard_patterns & set(analysis.patterns)})")
            return ModelChoice.REMOTE

        if analysis.difficulty_score >= settings.agent_routing_threshold:
            logger.debug(
                f"Routing: REMOTE (difficulty {analysis.difficulty_score:.2f} >= "
                f"{settings.agent_routing_threshold})"
            )
            return ModelChoice.REMOTE

        logger.debug(
            f"Routing: LOCAL (difficulty {analysis.difficulty_score:.2f} < "
            f"{settings.agent_routing_threshold})"
        )
        return ModelChoice.LOCAL

    def get_model(
        self,
        choice: ModelChoice,
        *,
        escalated: bool = False,
        provider: str | None = None,
    ) -> BaseModelClient:
        """Get the cached model client for the given choice (rebuilt if provider/model/loop changed)."""
        try:
            loop_id: int | None = id(asyncio.get_running_loop())
        except RuntimeError:
            loop_id = None

        resolved_provider = self.resolve_provider_for_choice(
            choice,
            escalated=escalated,
            provider=provider,
        )
        effective_model = _effective_model_for_provider(resolved_provider)
        cache_key = (choice, resolved_provider, effective_model, loop_id)

        client = self._clients.get(cache_key)
        if client is None:
            client = self._registry.get_client(provider=resolved_provider)
            self._clients[cache_key] = client
            if choice == ModelChoice.LOCAL:
                self._local_model = client
                self._local_loop_id = loop_id
            elif choice == ModelChoice.REMOTE:
                self._remote_model = client
                self._remote_loop_id = loop_id
        return client

    async def close(self) -> None:
        """Close model client connections. Call on app shutdown."""
        clients = list(self._clients.values())
        self._clients.clear()
        self._local_model = None
        self._local_loop_id = None
        self._remote_model = None
        self._remote_loop_id = None

        for client in clients:
            aclose = getattr(client, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"Error closing model client {type(client).__name__}: {exc}")

        logger.info("Model clients cleared")
