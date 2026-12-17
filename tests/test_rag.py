
import pytest

from app.rag import (
    INSUFFICIENT_INFORMATION,
    RAGPipeline,
)
from app.vector_store import RetrievedChunk


class FakeEmbeddings:
    def embed_query(self, text):
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    def __init__(self, chunks):
        self.chunks = chunks
        self.last_query_embedding = None
        self.last_top_k = None

    def search(self, query_embedding, top_k=5):
        self.last_query_embedding = query_embedding
        self.last_top_k = top_k
        return self.chunks


class FakeLLM:
    def __init__(self, answer="This is a grounded answer [S1]."):
        self.answer_text = answer
        self.last_prompt = None
        self.last_system_prompt = None

    def generate(
        self,
        prompt,
        system_prompt="",
        max_tokens=600,
        temperature=0.2,
    ):
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt
        return self.answer_text


@pytest.fixture
def sample_chunk():
    return RetrievedChunk(
        id="chunk-001",
        text="The company was founded in 2010.",
        metadata={
            "document_id": "doc-001",
            "file_name": "company_profile.pdf",
            "file_type": "pdf",
            "source_location": "Page 1",
        },
        distance=0.15,
    )


def test_rag_generates_answer(sample_chunk):
    embeddings = FakeEmbeddings()
    vector_store = FakeVectorStore([sample_chunk])
    llm = FakeLLM()

    pipeline = RAGPipeline(
        embeddings=embeddings,
        vector_store=vector_store,
        llm=llm,
    )

    result = pipeline.answer("When was the company founded?")

    assert result.answer == "This is a grounded answer [S1]."
    assert result.retrieved_chunks == 1
    assert len(result.sources) == 1
    assert result.sources[0]["citation"] == "[S1]"
    assert result.sources[0]["file_name"] == "company_profile.pdf"


def test_rag_passes_query_embedding_to_vector_store(sample_chunk):
    vector_store = FakeVectorStore([sample_chunk])

    pipeline = RAGPipeline(
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
        llm=FakeLLM(),
    )

    pipeline.answer("When was the company founded?")

    assert vector_store.last_query_embedding == [0.1, 0.2, 0.3]


def test_rag_returns_insufficient_information_when_no_chunks():
    llm = FakeLLM()

    pipeline = RAGPipeline(
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore([]),
        llm=llm,
    )

    result = pipeline.answer("What is the company revenue?")

    assert result.answer == INSUFFICIENT_INFORMATION
    assert result.sources == []
    assert result.retrieved_chunks == 0
    assert llm.last_prompt is None


def test_rag_rejects_empty_question():
    pipeline = RAGPipeline(
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore([]),
        llm=FakeLLM(),
    )

    with pytest.raises(ValueError, match="Question cannot be empty"):
        pipeline.answer("   ")


def test_rag_respects_top_k(sample_chunk):
    vector_store = FakeVectorStore([sample_chunk])

    pipeline = RAGPipeline(
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
        llm=FakeLLM(),
        top_k=3,
    )

    pipeline.answer("What happened?")

    assert vector_store.last_top_k == 3


def test_rag_rejects_invalid_top_k():
    with pytest.raises(ValueError, match="top_k"):
        RAGPipeline(
            embeddings=FakeEmbeddings(),
            vector_store=FakeVectorStore([]),
            llm=FakeLLM(),
            top_k=0,
        )


def test_rag_includes_document_context_in_prompt(sample_chunk):
    llm = FakeLLM()

    pipeline = RAGPipeline(
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore([sample_chunk]),
        llm=llm,
    )

    pipeline.answer("When was the company founded?")

    assert "The company was founded in 2010." in llm.last_prompt
    assert "company_profile.pdf" in llm.last_prompt
    assert "[S1]" in llm.last_prompt
