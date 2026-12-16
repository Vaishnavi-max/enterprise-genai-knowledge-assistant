
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import chromadb


@dataclass
class RetrievedChunk:
    id: str
    text: str
    metadata: dict[str, Any]
    distance: float


class ChromaVectorStore:
    """Persistent ChromaDB repository for document chunks."""

    def __init__(
        self,
        persist_directory: str | Path = "./data/chroma",
        collection_name: str = "enterprise_knowledge",
    ):
        if not collection_name.strip():
            raise ValueError("Collection name cannot be empty.")

        self.persist_directory = str(persist_directory)
        Path(self.persist_directory).mkdir(
            parents=True,
            exist_ok=True,
        )

        self.client = chromadb.PersistentClient(
            path=self.persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _chunk_id(metadata: Mapping[str, Any]) -> str:
        """Create a stable ID for each source chunk."""

        document_id = metadata.get("document_id")
        source_location = metadata.get("source_location")
        chunk_index = metadata.get("chunk_index", 0)

        if not document_id:
            raise ValueError("Chunk metadata requires document_id.")

        identity = (
            f"{document_id}|{source_location}|{chunk_index}"
        )

        return hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _clean_metadata(
        metadata: Mapping[str, Any],
    ) -> dict[str, str | int | float | bool]:
        """Keep only Chroma-compatible metadata values."""

        cleaned = {}

        for key, value in metadata.items():
            if value is None:
                continue

            if isinstance(value, (str, int, float, bool)):
                cleaned[key] = value
            else:
                cleaned[key] = str(value)

        return cleaned

    def add_chunks(
        self,
        chunks: Sequence[Any],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Insert or update chunks and their embeddings."""

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match."
            )

        if not chunks:
            return 0

        ids = []
        documents = []
        metadatas = []
        vectors = []

        for chunk, embedding in zip(chunks, embeddings):
            text = chunk.text.strip()

            if not text:
                raise ValueError("Cannot index an empty chunk.")

            metadata = self._clean_metadata(chunk.metadata)

            ids.append(self._chunk_id(metadata))
            documents.append(text)
            metadatas.append(metadata)
            vectors.append([float(value) for value in embedding])

        dimensions = {len(vector) for vector in vectors}

        if 0 in dimensions or len(dimensions) != 1:
            raise ValueError("Embeddings must have consistent dimensions.")

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=vectors,
        )

        return len(ids)

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the nearest chunks using cosine distance."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_vector = [float(value) for value in query_embedding]

        if not query_vector:
            raise ValueError("Query embedding cannot be empty.")

        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, self.collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        retrieved = []

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for chunk_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            retrieved.append(
                RetrievedChunk(
                    id=chunk_id,
                    text=text,
                    metadata=metadata or {},
                    distance=float(distance),
                )
            )

        return retrieved

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks belonging to a document."""

        if not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        existing = self.collection.get(
            where={"document_id": document_id},
            include=[],
        )

        ids = existing["ids"]

        if ids:
            self.collection.delete(ids=ids)

        return len(ids)

    def count(self) -> int:
        """Return the number of indexed chunks."""
        return self.collection.count()
