
from dataclasses import dataclass
from unittest.mock import Mock

import pytest

from app.vector_store import SupabaseVectorStore


@dataclass
class FakeChunk:
    text: str
    metadata: dict


def make_response(json_data=None, headers=None):
    response = Mock()
    response.json.return_value = json_data
    response.headers = headers or {}
    response.raise_for_status.return_value = None
    return response


@pytest.fixture
def store():
    vector_store = SupabaseVectorStore(
        supabase_url="https://test-project.supabase.co",
        service_role_key="test-service-role-key",
        collection_name="test_knowledge",
    )

    # Replace the real HTTP session with a mock.
    vector_store.session = Mock()
    vector_store.session.headers = Mock()

    return vector_store


@pytest.fixture
def embedding():
    return [0.1] * 384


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


def test_add_and_count_chunks(store, embedding):
    chunks = [
        make_chunk("Finance policy", "doc1", "page:1"),
        make_chunk("HR policy", "doc1", "page:2"),
    ]

    store.session.post.return_value = make_response()

    added = store.add_chunks(
        chunks,
        [embedding, embedding],
    )

    assert added == 2
    assert store.session.post.call_count == 2

    chunk_request = store.session.post.call_args_list[1]

    assert chunk_request.args[0] == store.chunks_url
    assert len(chunk_request.kwargs["json"]) == 2

    store.session.get.return_value = make_response(
        headers={"Content-Range": "0-1/2"}
    )

    assert store.count() == 2


def test_search_returns_relevant_chunk(store, embedding):
    store.session.post.return_value = make_response(
        [
            {
                "id": "chunk-1",
                "content": "Finance policy",
                "metadata": {
                    "file_name": "policy.pdf",
                    "source_location": "page:1",
                },
                "distance": 0.12,
            }
        ]
    )

    results = store.search(
        embedding,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0].id == "chunk-1"
    assert results[0].text == "Finance policy"
    assert results[0].metadata["file_name"] == "policy.pdf"
    assert results[0].metadata["source_location"] == "page:1"
    assert results[0].distance == pytest.approx(0.12)

    request_payload = store.session.post.call_args.kwargs["json"]

    assert request_payload["match_count"] == 1
    assert request_payload["filter"] == {}


def test_search_applies_metadata_filter(store, embedding):
    store.session.post.return_value = make_response([])

    store.search(
        embedding,
        top_k=3,
        where={"file_type": "pdf"},
    )

    request_payload = store.session.post.call_args.kwargs["json"]

    assert request_payload["filter"] == {"file_type": "pdf"}
    assert request_payload["match_count"] == 3


def test_upsert_uses_stable_chunk_ids(store, embedding):
    chunk = make_chunk("Finance policy", "doc1", "page:1")

    store.session.post.return_value = make_response()

    store.add_chunks([chunk], [embedding])
    first_chunk_request = store.session.post.call_args_list[1]
    first_id = first_chunk_request.kwargs["json"][0]["id"]

    store.add_chunks([chunk], [embedding])
    second_chunk_request = store.session.post.call_args_list[3]
    second_id = second_chunk_request.kwargs["json"][0]["id"]

    assert first_id == second_id


def test_add_chunks_creates_separate_document_records(store, embedding):
    chunks = [
        make_chunk("Finance policy", "doc1", "page:1"),
        make_chunk("HR policy", "doc2", "page:1"),
    ]

    store.session.post.return_value = make_response()

    added = store.add_chunks(
        chunks,
        [embedding, embedding],
    )

    assert added == 2
    assert store.session.post.call_count == 3

    first_document = store.session.post.call_args_list[0]
    second_document = store.session.post.call_args_list[1]

    assert first_document.kwargs["json"]["document_id"] == "doc1"
    assert second_document.kwargs["json"]["document_id"] == "doc2"


def test_delete_document(store):
    store.session.get.return_value = make_response(
        headers={"Content-Range": "0-0/1"}
    )
    store.session.delete.return_value = make_response()

    deleted = store.delete_document("doc1")

    assert deleted == 1
    store.session.delete.assert_called_once()

    request = store.session.delete.call_args

    assert request.args[0] == store.documents_url
    assert request.kwargs["params"] == {
        "document_id": "eq.doc1"
    }


def test_delete_nonexistent_document(store):
    store.session.get.return_value = make_response(
        headers={"Content-Range": "*/0"}
    )
    store.session.delete.return_value = make_response()

    assert store.delete_document("missing-document") == 0


def test_empty_collection_search(store, embedding):
    store.session.post.return_value = make_response([])

    assert store.search(embedding) == []


def test_invalid_top_k(store, embedding):
    with pytest.raises(ValueError):
        store.search(embedding, top_k=0)


def test_invalid_query_embedding_dimension(store):
    with pytest.raises(ValueError):
        store.search([1.0, 0.0])


def test_mismatched_chunk_and_embedding_count(store, embedding):
    chunk = make_chunk("Finance policy", "doc1", "page:1")

    with pytest.raises(ValueError):
        store.add_chunks([chunk], [])


def test_missing_document_id(store, embedding):
    chunk = FakeChunk(
        text="Test content",
        metadata={"file_name": "test.txt"},
    )

    with pytest.raises(ValueError):
        store.add_chunks([chunk], [embedding])


def test_invalid_embedding_dimension(store):
    chunk = make_chunk("Finance policy", "doc1", "page:1")

    with pytest.raises(ValueError):
        store.add_chunks([chunk], [[1.0, 0.0]])


def test_empty_chunk_rejected(store, embedding):
    chunk = make_chunk("   ", "doc1", "page:1")

    with pytest.raises(ValueError):
        store.add_chunks([chunk], [embedding])


def test_empty_chunk_list(store):
    assert store.add_chunks([], []) == 0
    store.session.post.assert_not_called()


def test_delete_empty_document_id(store):
    with pytest.raises(ValueError):
        store.delete_document(" ")


def test_list_documents(store):
    store.session.get.side_effect = [
        make_response(
            [
                {
                    "document_id": "doc1",
                    "file_name": "policy.pdf",
                    "file_type": "pdf",
                }
            ]
        ),
        make_response(
            headers={"Content-Range": "0-1/2"}
        ),
    ]

    documents = store.list_documents()

    assert len(documents) == 1
    assert documents[0]["document_id"] == "doc1"
    assert documents[0]["chunks"] == 2


def test_count_without_content_range(store):
    store.session.get.return_value = make_response()

    assert store.count() == 0


def test_http_error_propagates_during_search(store, embedding):
    response = Mock()
    response.raise_for_status.side_effect = RuntimeError(
        "Supabase request failed"
    )

    store.session.post.return_value = response

    with pytest.raises(RuntimeError, match="Supabase request failed"):
        store.search(embedding)


def test_close_closes_session(store):
    store.close()

    store.session.close.assert_called_once()
