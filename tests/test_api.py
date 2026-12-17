
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.main as main


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeCollection:
    def __init__(self):
        self.metadatas = []
        self.ids = []

    def get(self, include=None):
        return {
            "ids": self.ids.copy(),
            "metadatas": self.metadatas.copy(),
        }


class FakeVectorStore:
    def __init__(self):
        self.collection = FakeCollection()

    def add_chunks(self, chunks, embeddings):
        for index, chunk in enumerate(chunks):
            self.collection.ids.append(f"chunk-{len(self.collection.ids)}")
            self.collection.metadatas.append(chunk.metadata.copy())

        return len(chunks)

    def delete_document(self, document_id):
        remaining_ids = []
        remaining_metadata = []
        deleted = 0

        for chunk_id, metadata in zip(
            self.collection.ids,
            self.collection.metadatas,
        ):
            if metadata.get("document_id") == document_id:
                deleted += 1
            else:
                remaining_ids.append(chunk_id)
                remaining_metadata.append(metadata)

        self.collection.ids = remaining_ids
        self.collection.metadatas = remaining_metadata

        return deleted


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

    monkeypatch.setattr(
        main,
        "create_rag_pipeline",
        lambda: pipeline,
    )

    with TestClient(main.app) as client:
        yield client, pipeline


def test_health_endpoint(api_client):
    client, _ = api_client

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_upload_txt_document(api_client):
    client, _ = api_client

    response = client.post(
        "/documents/upload",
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
        files={
            "file": (
                "company.txt",
                b"Acme Technologies was founded in 2015.",
                "text/plain",
            )
        },
    )

    assert upload_response.status_code == 200

    response = client.get("/documents")

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["file_name"] == "company.txt"


def test_ask_endpoint(api_client):
    client, _ = api_client

    response = client.post(
        "/ask",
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
        files={
            "file": (
                "company.txt",
                b"Acme Technologies was founded in 2015.",
                "text/plain",
            )
        },
    )

    document_id = upload_response.json()["document_id"]

    response = client.delete(f"/documents/{document_id}")

    assert response.status_code == 200
    assert response.json()["chunks_deleted"] > 0

    listing = client.get("/documents")
    assert listing.json() == []


def test_delete_unknown_document(api_client):
    client, _ = api_client

    response = client.delete("/documents/unknown-document")

    assert response.status_code == 404
