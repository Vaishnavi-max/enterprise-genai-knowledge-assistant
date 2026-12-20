from typing import Sequence

from fastembed import TextEmbedding


class SentenceTransformerEmbeddings:
    """
    Generate document and query embeddings using FastEmbed (ONNX).

    The class name is retained to preserve compatibility with the
    existing RAG pipeline and vector store.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 16,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):
        """Load the embedding model only when first required."""

        if self._model is None:
            self._model = TextEmbedding(
                model_name=self.model_name,
            )

        return self._model

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        if isinstance(texts, str):
            raise TypeError("Expected a sequence of strings, not one string.")

        if not texts:
            return []

        if any(not isinstance(text, str) for text in texts):
            raise TypeError("All inputs must be strings.")

        if any(not text.strip() for text in texts):
            raise ValueError("Embedding input cannot contain empty text.")

        vectors = self.model.embed(
            list(texts),
            batch_size=self.batch_size,
        )

        return [
            [float(value) for value in vector]
            for vector in vectors
        ]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embeddings for document chunks."""

        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a search query."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Query must be a non-empty string.")

        return self._encode([text])[0]