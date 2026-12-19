"""
Application configuration.
Loads from environment variables with sensible defaults.
"""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- App ----
    app_name: str = "Crossfire"
    app_version: str = "1.0.0rc1"
    debug: bool = False
    crossfire_data_dir: str = ""

    # ---- Provider Routing ----
    crossfire_provider: str = "auto"
    crossfire_escalation_provider: str = ""

    # ---- Fireworks AI ----
    fireworks_api_key: str = Field(default="", description="Fireworks AI API key")
    fireworks_model: str = "accounts/fireworks/models/gemma2-27b-it"
    fireworks_max_tokens: int = 4096
    fireworks_temperature: float = 0.2

    # ---- Anthropic ----
    anthropic_api_key: str = Field(default="", description="Anthropic API key")
    anthropic_model: str = "claude-sonnet-4-6"
    anthropic_max_tokens: int = 8192
    anthropic_temperature: float = 0.2

    # ---- OpenAI ----
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_model: str = "gpt-4o"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_max_tokens: int = 4096
    openai_temperature: float = 0.2

    # ---- Gemini (OpenAI-compat) ----
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    gemini_model: str = "gemini-2.5-flash"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    gemini_max_tokens: int = 8192

    # ---- OpenRouter ----
    openrouter_api_key: str = Field(default="", description="OpenRouter API key")
    openrouter_model: str = "anthropic/claude-sonnet-4-6"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # ---- Ollama (Local OpenAI-compat) ----
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5-coder:14b"
    ollama_max_tokens: int = 4096
    ollama_temperature: float = 0.2

    # ---- vLLM (Local Model) ----
    vllm_url: str = "http://localhost:8001"
    vllm_model: str = "unsloth/gemma-4-12b-it"
    vllm_max_tokens: int = 4096
    vllm_temperature: float = 0.2

    # ---- AMD GPU ----
    amd_gpu_enabled: bool = True
    pytorch_rocm_arch: str = "gfx942"
    hsa_override_gfx_version: str = ""  # MI300X is gfx942 — no override needed

    # ---- RAG ----
    chroma_persist_dir: str = "./chroma_db"
    chroma_host: str = ""
    chroma_port: int = 8000
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rag_top_k: int = 5

    # ---- Sandbox ----
    sandbox_container: str = "crossfire-sandbox"
    sandbox_timeout: int = 60
    sandbox_memory_gb: int = 8
    sandbox_workdir: str = ""
    sandbox_host_workdir: str = ""
    hip_platform: str = "amd"  # "amd" or "nvidia" (optional pre-validation)

    # ---- Agent ----
    agent_max_iterations: int = 5
    agent_routing_threshold: float = 0.4
    agent_diff_threshold: float = 1e-5

    # ---- API ----
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    # ---- Redis ----
    redis_url: str = "redis://localhost:6379/0"

    # ---- Demo Auth ----
    demo_basic_auth_user: str = ""
    demo_basic_auth_pass: str = ""
    allow_unauthenticated_api: bool = False

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def chroma_available(self) -> bool:
        return bool(self.chroma_host)

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(cls, v: str) -> str:
        origins = [o.strip() for o in v.split(",") if o.strip()]
        if "*" in origins:
            raise ValueError("Wildcard '*' is not allowed in cors_origins when credentials are enabled")
        return v

    @field_validator("agent_routing_threshold")
    @classmethod
    def validate_threshold(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("agent_routing_threshold must be in [0, 1]")
        return v


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()


# Convenience export
settings = get_settings()
