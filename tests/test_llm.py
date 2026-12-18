
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.llm import (
    FallbackLLMProvider,
    GeminiProvider,
    GroqProvider,
)


class MockGroqClient:
    def __init__(self, content="Test answer"):
        self.content = content
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )
        self.last_request = None

    def create(self, **kwargs):
        self.last_request = kwargs

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.content)
                )
            ]
        )


class MockGeminiClient:
    def __init__(self, content="Gemini test answer"):
        self.content = content
        self.models = SimpleNamespace(
            generate_content=self.generate_content
        )
        self.last_request = None

    def generate_content(self, **kwargs):
        self.last_request = kwargs
        return SimpleNamespace(text=self.content)


def test_groq_provider_generates_answer():
    client = MockGroqClient("This is a test answer.")
    provider = GroqProvider(
        api_key="test-key",
        model="test-model",
        client=client,
    )

    result = provider.generate("What is RAG?")

    assert result == "This is a test answer."
    assert client.last_request["model"] == "test-model"


def test_groq_provider_passes_system_prompt():
    client = MockGroqClient()
    provider = GroqProvider(
        api_key="test-key",
        client=client,
    )

    provider.generate(
        "Explain semantic search.",
        system_prompt="Answer using the provided context.",
    )

    assert client.last_request["messages"][0]["content"] == (
        "Answer using the provided context."
    )


def test_empty_prompt_is_rejected():
    provider = GroqProvider(
        api_key="test-key",
        client=MockGroqClient(),
    )

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        provider.generate("   ")


def test_invalid_max_tokens_is_rejected():
    provider = GroqProvider(
        api_key="test-key",
        client=MockGroqClient(),
    )

    with pytest.raises(ValueError, match="max_tokens"):
        provider.generate("Explain RAG", max_tokens=1000)


def test_empty_model_response_is_rejected():
    provider = GroqProvider(
        api_key="test-key",
        client=MockGroqClient(content=""),
    )

    with pytest.raises(RuntimeError, match="empty response"):
        provider.generate("Explain RAG")


def test_gemini_provider_generates_answer():
    client = MockGeminiClient("Gemini generated answer.")
    provider = GeminiProvider(
        api_key="test-key",
        model="test-gemini-model",
        client=client,
    )

    result = provider.generate("What is RAG?")

    assert result == "Gemini generated answer."
    assert client.last_request["model"] == "test-gemini-model"


def test_gemini_provider_passes_system_prompt():
    client = MockGeminiClient()
    provider = GeminiProvider(
        api_key="test-key",
        client=client,
    )

    provider.generate(
        "Explain semantic search.",
        system_prompt="Use only the supplied context.",
    )

    config = client.last_request["config"]
    assert config.system_instruction == "Use only the supplied context."


def test_gemini_provider_rejects_empty_response():
    provider = GeminiProvider(
        api_key="test-key",
        client=MockGeminiClient(content=""),
    )

    with pytest.raises(RuntimeError, match="empty response"):
        provider.generate("Explain RAG")


def test_fallback_provider_uses_primary_provider():
    primary = Mock()
    primary.generate.return_value = "Primary answer"

    secondary = Mock()

    provider = FallbackLLMProvider([primary, secondary])

    result = provider.generate("Explain RAG")

    assert result == "Primary answer"
    primary.generate.assert_called_once()
    secondary.generate.assert_not_called()


def test_fallback_provider_uses_secondary_after_transient_error():
    primary = Mock()
    primary.generate.side_effect = TimeoutError("Temporary timeout")

    secondary = Mock()
    secondary.generate.return_value = "Fallback answer"

    provider = FallbackLLMProvider([primary, secondary])

    result = provider.generate("Explain RAG")

    assert result == "Fallback answer"
    primary.generate.assert_called_once()
    secondary.generate.assert_called_once()


def test_fallback_provider_does_not_fallback_on_non_transient_error():
    primary = Mock()
    primary.generate.side_effect = ValueError("Invalid request")

    secondary = Mock()

    provider = FallbackLLMProvider([primary, secondary])

    with pytest.raises(ValueError, match="Invalid request"):
        provider.generate("Explain RAG")

    secondary.generate.assert_not_called()


def test_fallback_provider_rejects_empty_provider_list():
    with pytest.raises(ValueError, match="At least one LLM provider"):
        FallbackLLMProvider([])
