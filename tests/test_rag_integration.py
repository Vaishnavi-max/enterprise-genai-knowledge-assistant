
import math
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from app.chunking import chunk_records
from app.embeddings import SentenceTransformerEmbeddings
from app.loaders import load_document
from app.llm import GroqProvider
from app.rag import RAGPipeline
from app.vector_store import RetrievedChunk


load_dotenv()


class InMemoryVectorStore:
    """Lightweight vector store for isolated RAG integration testing."""

    def __init__(self):
        self.chunks = []

    def add_chunks(self, chunks, embeddings):
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must match.")

        for index, (chunk, embedding) in enumerate(
            zip(chunks, embeddings)
        ):
            self.chunks.append(
                RetrievedChunk(
                    id=f"chunk-{index}",
                    text=chunk.text,
                    metadata=chunk.metadata.copy(),
                    distance=0.0,
                )
            )

            self.chunks[-1].metadata["_test_embedding"] = [
                float(value) for value in embedding
            ]

        return len(chunks)

    def search(self, query_embedding, top_k=5, where=None):
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query = [float(value) for value in query_embedding]
        query_norm = math.sqrt(sum(value * value for value in query))

        if query_norm == 0:
            return []

        results = []

        for chunk in self.chunks:
            metadata = chunk.metadata

            if where and not all(
                metadata.get(key) == value
                for key, value in where.items()
            ):
                continue

            embedding = metadata["_test_embedding"]

            dot_product = sum(
                left * right
                for left, right in zip(query, embedding)
            )

            embedding_norm = math.sqrt(
                sum(value * value for value in embedding)
            )

            if embedding_norm == 0:
                continue

            similarity = dot_product / (
                query_norm * embedding_norm
            )

            distance = 1.0 - similarity

            clean_metadata = {
                key: value
                for key, value in metadata.items()
                if key != "_test_embedding"
            }

            results.append(
                RetrievedChunk(
                    id=chunk.id,
                    text=chunk.text,
                    metadata=clean_metadata,
                    distance=distance,
                )
            )

        results.sort(key=lambda item: item.distance)

        return results[:top_k]

    def close(self):
        self.chunks.clear()


@pytest.mark.integration
def test_real_document_to_groq_rag():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        pytest.skip("GROQ_API_KEY is not configured.")

    document_path = (
        Path(__file__).parent.parent
        / "data"
        / "sample_knowledge.txt"
    )

    assert document_path.exists()

    # 1. Load the document.
    records = load_document(document_path)
    assert records

    # 2. Split extracted records into chunks.
    chunks = chunk_records(
        records,
        chunk_size=1000,
        overlap=150,
    )
    assert chunks

    # 3. Generate local embeddings.
    embeddings = SentenceTransformerEmbeddings()

    vectors = embeddings.embed_documents(
        [chunk.text for chunk in chunks]
    )

    assert len(vectors) == len(chunks)

    # 4. Store chunks in an isolated in-memory vector store.
    vector_store = InMemoryVectorStore()

    stored_count = vector_store.add_chunks(chunks, vectors)
    assert stored_count == len(chunks)

    # 5. Create the RAG pipeline.
    pipeline = RAGPipeline(
        embeddings=embeddings,
        vector_store=vector_store,
        llm=GroqProvider(api_key=api_key),
        top_k=3,
    )

    try:
        # 6. Ask a question requiring document context.
        result = pipeline.answer(
            "In which year was Acme Technologies founded?"
        )

        # 7. Validate the generated response and citations.
        assert result.answer
        assert "2015" in result.answer
        assert result.retrieved_chunks > 0
        assert result.sources

        assert any(
            source["file_name"] == "sample_knowledge.txt"
            for source in result.sources
        )

    finally:
        vector_store.close()
