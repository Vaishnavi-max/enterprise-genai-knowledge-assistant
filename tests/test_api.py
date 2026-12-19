
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.main as main


TEST_API_TOKEN = "test-api-token"
AUTH_HEADERS = {"X-API-Key": TEST_API_TOKEN}


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]


class FakeVectorStore:
    """In-memory fake implementing the Supabase vector-store interface."""

    def __init__(self):
        self.documents = {}
        self.chunks = []

    def add_chunks(self, chunks, embeddings):
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must match.")

        for chunk in chunks:
            metadata = chunk.metadata.copy()
            document_id = metadata["document_id"]

            self.documents[document_id] = {
                "document_id": document_id,
                "file_name": metadata.get("file_name", "Unknown"),
                "file_type": metadata.get("file_type", "Unknown"),
            }

            self.chunks.append({
                "id": f"chunk-{len(self.chunks)}",
                "document_id": document_id,
                "metadata": metadata,
            })

        return len(chunks)

    def list_documents(self):
        documents = []

        for document_id, document in self.documents.items():
            chunk_count = sum(
                1
                for chunk in self.chunks
                if chunk["document_id"] == document_id
            )

            documents.append({
                **document,
                "chunks": chunk_count,
            })

        return documents

    def delete_document(self, document_id):
        existing_count = sum(
            1
            for chunk in self.chunks
            if chunk["document_id"] == document_id
        )

        if existing_count == 0:
            return 0

        self.chunks = [
            chunk
            for chunk in self.chunks
            if chunk["document_id"] != document_id
        ]

        self.documents.pop(document_id, None)

        return existing_count

    def close(self):
        pass


class FakeRAGPipeline:
    def __init__(self):
        self.embeddings = FakeEmbeddings()
        self.vector_store = FakeVectorStore()

    def answer(self, question):
        return SimpleNamespace(
            answer=f"Test answer for: {question} [S1]",
            sources=[],
            retrieved_chunks=1,
        )


@pytest.fixture
def api_client(monkeypatch):
    pipeline = FakeRAGPipeline()

    monkeypatch.setenv("API_ACCESS_TOKEN", TEST_API_TOKEN)

    monkeypatch.setattr(
        main,
        "create_rag_pipeline",
        lambda: pipeline,
    )

    with TestClient(main.app) as client:
        yield client, pipeline


def test_health_endpoint_is_public(api_client):
    client, _ = api_client

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_upload_txt_document(api_client):
    client, _ = api_client

    response = client.post(
        "/documents/upload",
        headers=AUTH_HEADERS,
        files={
            "file": (
                "sample.txt",
                b"Acme Technologies was founded in 2015.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["file_name"] == "sample.txt"
    assert data["chunks_created"] > 0
    assert data["document_id"]


def test_reject_unsupported_file(api_client):
    client, _ = api_client

    response = client.post(
        "/documents/upload",
        headers=AUTH_HEADERS,
        files={
            "file": (
                "sample.exe",
                b"not a supported document",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 415


def test_reject_empty_file(api_client):
    client, _ = api_client

    response = client.post(
        "/documents/upload",
        headers=AUTH_HEADERS,
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400


def test_list_documents_after_upload(api_client):
    client, _ = api_client

    upload_response = client.post(
        "/documents/upload",
        headers=AUTH_HEADERS,
        files={
            "file": (
                "company.txt",
                b"Acme Technologies was founded in 2015.",
                "text/plain",
            )
        },
    )

    assert upload_response.status_code == 200

    response = client.get(
        "/documents",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["file_name"] == "company.txt"
    assert response.json()[0]["file_type"] == "txt"
    assert response.json()[0]["chunks"] > 0


def test_ask_endpoint(api_client):
    client, _ = api_client

    response = client.post(
        "/ask",
        headers=AUTH_HEADERS,
        json={"question": "When was Acme founded?"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == (
        "Test answer for: When was Acme founded? [S1]"
    )


def test_delete_document(api_client):
    client, _ = api_client

    upload_response = client.post(
        "/documents/upload",
        headers=AUTH_HEADERS,
        files={
            "file": (
                "company.txt",
                b"Acme Technologies was founded in 2015.",
                "text/plain",
            )
        },
    )

    assert upload_response.status_code == 200

    document_id = upload_response.json()["document_id"]

    response = client.delete(
        f"/documents/{document_id}",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["chunks_deleted"] > 0

    listing = client.get(
        "/documents",
        headers=AUTH_HEADERS,
    )

    assert listing.status_code == 200
    assert listing.json() == []


def test_delete_unknown_document(api_client):
    client, _ = api_client

    response = client.delete(
        "/documents/unknown-document",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    ("method", "url"),
    [
        ("GET", "/documents"),
        ("POST", "/ask"),
        ("DELETE", "/documents/unknown-document"),
    ],
)
def test_protected_endpoints_reject_missing_api_key(
    api_client,
    method,
    url,
):
    client, _ = api_client

    response = client.request(
        method,
        url,
        json={"question": "Test question"} if method == "POST" else None,
    )

    assert response.status_code == 401


def test_upload_rejects_missing_api_key(api_client):
    client, _ = api_client

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "sample.txt",
                b"Test content",
                "text/plain",
            )
        },
    )

    assert response.status_code == 401


def test_protected_endpoint_rejects_invalid_api_key(api_client):
    client, _ = api_client

    response = client.get(
        "/documents",
        headers={"X-API-Key": "incorrect-token"},
    )

    assert response.status_code == 401
