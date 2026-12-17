"""
Provider registry — resolves and instantiates configured LLM clients.

Supports anthropic, openai, ollama, vllm, fireworks, openrouter, and gemini
with automatic provider resolution and clean factory methods.
"""
from __future__ import annotations

from typing import ClassVar

from crossfire.config import settings
from crossfire.models.anthropic_client import AnthropicClient
from crossfire.models.base import BaseModelClient
from crossfire.models.fireworks_client import FireworksClient
from crossfire.models.openai_compat_client import OpenAICompatClient
from crossfire.models.vllm_client import VLLMClient


class ProviderRegistry:
    """Registry and factory for supported Crossfire LLM providers."""

    LOCAL_PROVIDERS: ClassVar[tuple[str, ...]] = ("vllm", "ollama")
    REMOTE_PROVIDERS: ClassVar[tuple[str, ...]] = (
        "anthropic",
        "fireworks",
        "openai",
        "gemini",
        "openrouter",
    )
    SUPPORTED_PROVIDERS: ClassVar[tuple[str, ...]] = REMOTE_PROVIDERS + LOCAL_PROVIDERS

    @classmethod
    def is_local_provider(cls, provider: str) -> bool:
        """Return True if the provider runs locally (vllm or ollama)."""
        return provider.strip().lower() in cls.LOCAL_PROVIDERS

    @classmethod
    def is_provider_configured(cls, provider: str) -> bool:
        """Return True if credentials/endpoint for the provider are configured."""
        norm = provider.strip().lower()
        checks = {
            "anthropic": bool(settings.anthropic_api_key),
            "fireworks": bool(settings.fireworks_api_key),
            "openai": bool(settings.openai_api_key),
            "gemini": bool(settings.gemini_api_key),
            "openrouter": bool(settings.openrouter_api_key),
            "vllm": bool(settings.vllm_url),
            "ollama": bool(settings.ollama_base_url),
        }
        return checks.get(norm, False)

    def available_providers(self) -> list[str]:
        """Return configured providers in resolution priority order."""
        return [p for p in self.SUPPORTED_PROVIDERS if self.is_provider_configured(p)]

    def available_remote_providers(self) -> list[str]:
        """Return configured remote providers in priority order."""
        return [p for p in self.REMOTE_PROVIDERS if self.is_provider_configured(p)]

    def resolve_provider(self, provider: str | None = None) -> str:
        """Resolve an explicit or 'auto' provider name to a concrete supported provider."""
        if provider is not None and provider.strip():
            norm = provider.strip().lower()
            if norm != "auto":
                if norm not in self.SUPPORTED_PROVIDERS:
                    raise ValueError(
                        f"Unknown provider {provider!r}. "
                        f"Supported providers: {', '.join(self.SUPPORTED_PROVIDERS)}"
                    )
                return norm

        configured = (settings.crossfire_provider or "auto").strip().lower()
        if configured and configured != "auto":
            if configured not in self.SUPPORTED_PROVIDERS:
                raise ValueError(
                    f"Unknown CROSSFIRE_PROVIDER {settings.crossfire_provider!r}. "
                    f"Supported providers: {', '.join(self.SUPPORTED_PROVIDERS)}"
                )
            return configured

        available = self.available_providers()
        if available:
            return available[0]
        return "vllm"

    def get_client(
        self,
        provider: str | None = None,
        model: str | None = None,
    ) -> BaseModelClient:
        """Instantiate the BaseModelClient for the resolved provider (and optional model)."""
        resolved = self.resolve_provider(provider)
        if resolved == "anthropic":
            return AnthropicClient(model=model)
        if resolved == "fireworks":
            return FireworksClient(model=model)
        if resolved == "vllm":
            return VLLMClient(model=model)
        if resolved in ("openai", "ollama", "gemini", "openrouter"):
            return OpenAICompatClient(provider=resolved, model=model)
        raise ValueError(f"Unsupported provider: {resolved!r}")
