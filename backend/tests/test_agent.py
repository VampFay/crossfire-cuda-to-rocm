"""
Tests for the agent routing logic.
"""
import pytest

from crossfire.agents.routing import ModelRouter
from crossfire.config import settings
from crossfire.models import (
    AnthropicClient,
    FireworksClient,
    OpenAICompatClient,
    VLLMClient,
)
from crossfire.schemas import AnalysisResult, ModelChoice, TranslationPattern


def make_analysis(
    patterns=None,
    difficulty=0.2,
    has_shared=False,
    has_warp=False,
    kernel_count=0,
    library_calls=None,
):
    """Helper to create an AnalysisResult."""
    return AnalysisResult(
        patterns=patterns or [],
        difficulty_score=difficulty,
        kernel_count=kernel_count,
        has_shared_memory=has_shared,
        has_warp_primitives=has_warp,
        library_calls=library_calls or [],
        file_dependencies=[],
        notes="test",
    )


class TestModelRouter:

    def test_easy_routes_to_local(self):
        """Low difficulty → LOCAL."""
        analysis = make_analysis(difficulty=0.1)
        router = ModelRouter()
        choice = router.route(analysis)
        assert choice == ModelChoice.LOCAL

    def test_hard_routes_to_remote(self):
        """High difficulty → REMOTE."""
        analysis = make_analysis(difficulty=0.8)
        router = ModelRouter()
        choice = router.route(analysis)
        assert choice == ModelChoice.REMOTE

    def test_force_remote(self):
        """force_remote should always pick REMOTE."""
        analysis = make_analysis(difficulty=0.1)
        router = ModelRouter()
        choice = router.route(analysis, force_remote=True)
        assert choice == ModelChoice.REMOTE

    def test_cudnn_routes_to_remote(self):
        """cuDNN pattern always goes REMOTE."""
        analysis = make_analysis(
            patterns=[TranslationPattern.CUDNN],
            difficulty=0.1,  # low difficulty but cuDNN forces remote
        )
        router = ModelRouter()
        choice = router.route(analysis)
        assert choice == ModelChoice.REMOTE

    def test_triton_routes_to_remote(self):
        """Triton pattern always goes REMOTE."""
        analysis = make_analysis(
            patterns=[TranslationPattern.TRITON],
            difficulty=0.1,
        )
        router = ModelRouter()
        choice = router.route(analysis)
        assert choice == ModelChoice.REMOTE

    def test_warp_shuffle_routes_to_remote(self):
        """Warp shuffle always goes REMOTE."""
        analysis = make_analysis(
            patterns=[TranslationPattern.WARP_SHUFFLE],
            difficulty=0.1,
        )
        router = ModelRouter()
        choice = router.route(analysis)
        assert choice == ModelChoice.REMOTE

    def test_threshold_boundary(self):
        """At exactly threshold, goes REMOTE."""
        from crossfire.config import settings
        analysis = make_analysis(difficulty=settings.agent_routing_threshold)
        router = ModelRouter()
        choice = router.route(analysis)
        assert choice == ModelChoice.REMOTE

    def test_just_below_threshold(self):
        """Just below threshold, goes LOCAL."""
        analysis = make_analysis(difficulty=settings.agent_routing_threshold - 0.01)
        router = ModelRouter()
        choice = router.route(analysis)
        assert choice == ModelChoice.LOCAL

    def test_backward_compatible_get_model_default_clients(self, monkeypatch):
        """Default auto mode routes LOCAL->VLLMClient and REMOTE->FireworksClient."""
        monkeypatch.setattr(settings, "crossfire_provider", "auto")
        monkeypatch.setattr(settings, "crossfire_escalation_provider", "")
        monkeypatch.setattr(settings, "anthropic_api_key", "")
        monkeypatch.setattr(settings, "fireworks_api_key", "fw-test")

        router = ModelRouter()
        assert isinstance(router.get_model(ModelChoice.LOCAL), VLLMClient)
        assert isinstance(router.get_model(ModelChoice.REMOTE), FireworksClient)

    def test_crossfire_provider_anthropic_routes_remote(self, monkeypatch):
        """CROSSFIRE_PROVIDER=anthropic routes directly to AnthropicClient."""
        monkeypatch.setattr(settings, "crossfire_provider", "anthropic")
        monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant-test")

        router = ModelRouter()
        choice = router.route(make_analysis(difficulty=0.1))
        assert choice == ModelChoice.REMOTE
        client = router.get_model(choice)
        assert isinstance(client, AnthropicClient)

    def test_crossfire_provider_anthropic_without_key_falls_back_local(self, monkeypatch):
        """If no remote provider is configured, never route to REMOTE."""
        monkeypatch.setattr(settings, "crossfire_provider", "anthropic")
        monkeypatch.setattr(settings, "crossfire_escalation_provider", "")
        monkeypatch.setattr(settings, "anthropic_api_key", "")
        monkeypatch.setattr(settings, "fireworks_api_key", "")
        monkeypatch.setattr(settings, "openai_api_key", "")
        monkeypatch.setattr(settings, "gemini_api_key", "")
        monkeypatch.setattr(settings, "openrouter_api_key", "")

        router = ModelRouter()
        assert router.route(make_analysis(difficulty=0.9), force_remote=True) == ModelChoice.LOCAL

    @pytest.mark.parametrize("local_provider", ["ollama", "vllm"])
    def test_escalation_from_local_to_anthropic(self, monkeypatch, local_provider):
        """Retry/oscillation escalation promotes ollama/vllm -> anthropic via CROSSFIRE_ESCALATION_PROVIDER."""
        monkeypatch.setattr(settings, "crossfire_provider", local_provider)
        monkeypatch.setattr(settings, "crossfire_escalation_provider", "anthropic")
        monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant-test")

        router = ModelRouter()
        easy = make_analysis(difficulty=0.1)

        initial_choice = router.route(easy)
        assert initial_choice == ModelChoice.LOCAL
        local_client = router.get_model(initial_choice)
        if local_provider == "ollama":
            assert isinstance(local_client, OpenAICompatClient)
            assert local_client.provider == "ollama"
        else:
            assert isinstance(local_client, VLLMClient)

        escalated_choice = router.route(easy, escalated=True)
        assert escalated_choice == ModelChoice.REMOTE
        remote_client = router.get_model(escalated_choice, escalated=True)
        assert isinstance(remote_client, AnthropicClient)
        # Even without explicit escalated=True kwarg (as in nodes.py), REMOTE picks escalation provider
        assert isinstance(router.get_model(ModelChoice.REMOTE), AnthropicClient)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
