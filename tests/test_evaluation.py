
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from evaluation import ragas_evaluator
from evaluation.ragas_evaluator import (
    evaluate_question_consistently,
    is_transient_evaluation_error,
)


def test_detects_timeout_error():
    assert is_transient_evaluation_error(
        TimeoutError("Request timed out")
    )


def test_detects_connection_error():
    assert is_transient_evaluation_error(
        ConnectionError("Connection failed")
    )


@pytest.mark.parametrize(
    "status_code",
    [408, 429, 500, 502, 503, 504],
)
def test_detects_transient_http_status_codes(status_code):
    error = Exception(f"HTTP {status_code}")
    error.status_code = status_code

    assert is_transient_evaluation_error(error)


def test_detects_wrapped_transient_error():
    try:
        try:
            raise TimeoutError("Request timed out")
        except TimeoutError as original:
            raise RuntimeError("Evaluation failed") from original
    except RuntimeError as wrapped:
        assert is_transient_evaluation_error(wrapped)


def test_rejects_non_transient_error():
    assert not is_transient_evaluation_error(
        ValueError("Invalid evaluation input")
    )


def test_uses_gemini_when_primary_succeeds():
    primary_faithfulness = SimpleNamespace(
        ascore=AsyncMock(return_value=SimpleNamespace(value=0.9))
    )
    primary_relevancy = SimpleNamespace(
        ascore=AsyncMock(return_value=SimpleNamespace(value=0.95))
    )

    fallback_faithfulness = SimpleNamespace(ascore=AsyncMock())
    fallback_relevancy = SimpleNamespace(ascore=AsyncMock())

    result = asyncio.run(
        evaluate_question_consistently(
            faithfulness_metric=primary_faithfulness,
            relevancy_metric=primary_relevancy,
            fallback_faithfulness_metric=fallback_faithfulness,
            fallback_relevancy_metric=fallback_relevancy,
            question="What is RAG?",
            answer="RAG combines retrieval and generation.",
            retrieved_contexts=["RAG combines retrieval and generation."],
        )
    )

    assert result["faithfulness"] == 0.9
    assert result["answer_relevancy"] == 0.95
    assert result["evaluation_provider"] == "Google Gemini"

    fallback_faithfulness.ascore.assert_not_called()
    fallback_relevancy.ascore.assert_not_called()


def test_retries_both_metrics_with_groq_after_timeout():
    primary_faithfulness = SimpleNamespace(
        ascore=AsyncMock(side_effect=TimeoutError("Request timed out"))
    )
    primary_relevancy = SimpleNamespace(ascore=AsyncMock())

    fallback_faithfulness = SimpleNamespace(
        ascore=AsyncMock(return_value=SimpleNamespace(value=0.8))
    )
    fallback_relevancy = SimpleNamespace(
        ascore=AsyncMock(return_value=SimpleNamespace(value=0.9))
    )

    result = asyncio.run(
        evaluate_question_consistently(
            faithfulness_metric=primary_faithfulness,
            relevancy_metric=primary_relevancy,
            fallback_faithfulness_metric=fallback_faithfulness,
            fallback_relevancy_metric=fallback_relevancy,
            question="What is RAG?",
            answer="RAG combines retrieval and generation.",
            retrieved_contexts=["RAG combines retrieval and generation."],
        )
    )

    assert result["faithfulness"] == 0.8
    assert result["answer_relevancy"] == 0.9
    assert result["evaluation_provider"] == "Groq"

    primary_relevancy.ascore.assert_not_called()
    fallback_faithfulness.ascore.assert_called_once()
    fallback_relevancy.ascore.assert_called_once()


def test_does_not_fallback_for_non_transient_error():
    primary_faithfulness = SimpleNamespace(
        ascore=AsyncMock(
            side_effect=ValueError("Invalid evaluation input")
        )
    )
    primary_relevancy = SimpleNamespace(ascore=AsyncMock())

    fallback_faithfulness = SimpleNamespace(ascore=AsyncMock())
    fallback_relevancy = SimpleNamespace(ascore=AsyncMock())

    with pytest.raises(ValueError, match="Invalid evaluation input"):
        asyncio.run(
            evaluate_question_consistently(
                faithfulness_metric=primary_faithfulness,
                relevancy_metric=primary_relevancy,
                fallback_faithfulness_metric=fallback_faithfulness,
                fallback_relevancy_metric=fallback_relevancy,
                question="What is RAG?",
                answer="RAG combines retrieval and generation.",
                retrieved_contexts=["RAG combines retrieval and generation."],
            )
        )

    fallback_faithfulness.ascore.assert_not_called()
    fallback_relevancy.ascore.assert_not_called()


def test_evaluation_failure_is_reraised_and_checkpointed(monkeypatch):
    original_error = RuntimeError("Simulated evaluation failure")

    dataset = [
        {
            "id": "test-1",
            "question": "What is RAG?",
            "answerable": True,
        }
    ]

    fake_client = SimpleNamespace(close=AsyncMock())

    fake_pipeline = SimpleNamespace(
        embeddings=object(),
        answer=Mock(
            return_value=SimpleNamespace(
                answer="RAG combines retrieval and generation.",
                retrieved_chunks=["chunk-1"],
                retrieved_contexts=["RAG combines retrieval and generation."],
            )
        ),
    )

    monkeypatch.setattr(
        ragas_evaluator,
        "load_dataset",
        lambda: dataset,
    )
    monkeypatch.setattr(
        ragas_evaluator,
        "load_checkpoint",
        lambda dataset_ids: {},
    )
    monkeypatch.setattr(
        ragas_evaluator,
        "create_rag_pipeline",
        lambda: fake_pipeline,
    )
    monkeypatch.setattr(
        ragas_evaluator,
        "create_evaluation_components",
        lambda embeddings: (
            [fake_client],
            None,
            None,
            None,
            None,
        ),
    )

    checkpoint_mock = Mock()
    monkeypatch.setattr(
        ragas_evaluator,
        "save_checkpoint",
        checkpoint_mock,
    )

    async def fail_during_evaluation(**kwargs):
        raise original_error

    monkeypatch.setattr(
        ragas_evaluator,
        "evaluate_question_consistently",
        fail_during_evaluation,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated evaluation failure",
    ) as error_info:
        asyncio.run(ragas_evaluator.evaluate_dataset())

    assert error_info.value is original_error
    checkpoint_mock.assert_called()
    fake_client.close.assert_awaited_once()
