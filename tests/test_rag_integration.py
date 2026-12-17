
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from app.chunking import chunk_records
from app.embeddings import SentenceTransformerEmbeddings
from app.loaders import load_document
from app.llm import GroqProvider
from app.rag import RAGPipeline
from app.vector_store import ChromaVectorStore


load_dotenv()


@pytest.mark.integration
def test_real_document_to_groq_rag(tmp_path):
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

    # 4. Store chunks in an isolated ChromaDB database.
    vector_store = ChromaVectorStore(
        persist_directory=tmp_path / "chroma",
        collection_name="rag_integration_test",
    )

    stored_count = vector_store.add_chunks(chunks, vectors)
    assert stored_count == len(chunks)

    # 5. Create the RAG pipeline.
    pipeline = RAGPipeline(
        embeddings=embeddings,
        vector_store=vector_store,
        llm=GroqProvider(api_key=api_key),
        top_k=3,
    )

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
