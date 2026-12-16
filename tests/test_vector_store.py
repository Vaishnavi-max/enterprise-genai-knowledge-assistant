
from dataclasses import dataclass

import pytest

from app.vector_store import ChromaVectorStore


@dataclass
class FakeChunk:
    text: str
    metadata: dict


@pytest.fixture
def store(tmp_path):
    return ChromaVectorStore(
        persist_directory=tmp_path / "chroma",
        collection_name="test_knowledge",
    )


def make_chunk(text, document_id, location, index=0):
    return FakeChunk(
        text=text,
        metadata={
            "document_id": document_id,
            "file_name": "policy.pdf",
            "file_type": "pdf",
            "source_location": location,
            "chunk_index": index,
        },
    )


def test_add_and_count_chunks(store):
    chunks = [
        make_chunk("Finance policy", "doc1", "page:1"),
        make_chunk("HR policy", "doc1", "page:2"),
    ]

    embeddings = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    added = store.add_chunks(chunks, embeddings)

    assert added == 2
    assert store.count() == 2


def test_search_returns_relevant_chunk(store):
    chunks = [
        make_chunk("Finance policy", "doc1", "page:1"),
        make_chunk("HR policy", "doc1", "page:2"),
    ]

    store.add_chunks(
        chunks,
        [[1.0, 0.0], [0.0, 1.0]],
    )

    results = store.search([1.0, 0.0], top_k=1)

    assert len(results) == 1
    assert results[0].text == "Finance policy"
    assert results[0].metadata["file_name"] == "policy.pdf"
    assert results[0].metadata["source_location"] == "page:1"


def test_upsert_does_not_create_duplicates(store):
    chunk = make_chunk("Finance policy", "doc1", "page:1")

    store.add_chunks([chunk], [[1.0, 0.0]])
    store.add_chunks([chunk], [[1.0, 0.0]])

    assert store.count() == 1


def test_delete_document(store):
    chunks = [
        make_chunk("Finance policy", "doc1", "page:1"),
        make_chunk("HR policy", "doc2", "page:1"),
    ]

    store.add_chunks(chunks, [[1.0, 0.0], [0.0, 1.0]])

    deleted = store.delete_document("doc1")

    assert deleted == 1
    assert store.count() == 1


def test_empty_collection_search(store):
    assert store.search([1.0, 0.0]) == []


def test_invalid_top_k(store):
    with pytest.raises(ValueError):
        store.search([1.0, 0.0], top_k=0)


def test_mismatched_chunk_and_embedding_count(store):
    chunk = make_chunk("Finance policy", "doc1", "page:1")

    with pytest.raises(ValueError):
        store.add_chunks([chunk], [])


def test_missing_document_id(store):
    chunk = FakeChunk(
        text="Test content",
        metadata={"file_name": "test.txt"},
    )

    with pytest.raises(ValueError):
        store.add_chunks([chunk], [[1.0, 0.0]])


def test_delete_nonexistent_document(store):
    assert store.delete_document("missing-document") == 0
