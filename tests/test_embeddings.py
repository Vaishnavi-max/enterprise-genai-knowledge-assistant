
import numpy as np
import pytest

from app.embeddings import SentenceTransformerEmbeddings


class FakeSentenceTransformer:
    def __init__(self, model_name, device):
        self.model_name = model_name
        self.device = device

    def encode(
        self,
        texts,
        batch_size,
        normalize_embeddings,
        convert_to_numpy,
        show_progress_bar,
    ):
        assert self.device == "cpu"
        assert normalize_embeddings is True

        vectors = []

        for text in texts:
            vector = np.array([len(text), 1.0], dtype=float)
            vector = vector / np.linalg.norm(vector)
            vectors.append(vector)

        return np.array(vectors)


@pytest.fixture
def embedder(monkeypatch):
    monkeypatch.setattr(
        "app.embeddings.SentenceTransformer",
        FakeSentenceTransformer,
    )

    return SentenceTransformerEmbeddings(batch_size=2)


def test_document_embeddings(embedder):
    vectors = embedder.embed_documents(["hello", "world"])

    assert len(vectors) == 2
    assert len(vectors[0]) == 2


def test_query_embedding(embedder):
    vector = embedder.embed_query("knowledge assistant")

    assert len(vector) == 2
    assert all(isinstance(value, float) for value in vector)


def test_empty_document_list(embedder):
    assert embedder.embed_documents([]) == []


def test_empty_query_raises_error(embedder):
    with pytest.raises(ValueError):
        embedder.embed_query("   ")


def test_empty_document_text_raises_error(embedder):
    with pytest.raises(ValueError):
        embedder.embed_documents(["hello", ""])


def test_model_loads_lazily(embedder):
    assert embedder._model is None

    embedder.embed_query("test")

    assert embedder._model is not None


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        SentenceTransformerEmbeddings(batch_size=0)
