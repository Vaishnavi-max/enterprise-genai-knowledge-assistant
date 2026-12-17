
from types import SimpleNamespace

import pytest

from app.llm import GroqProvider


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
