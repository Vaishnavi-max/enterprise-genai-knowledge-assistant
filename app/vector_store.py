
import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import requests


@dataclass
class RetrievedChunk:
    id: str
    text: str
    metadata: dict[str, Any]
    distance: float


class ChromaVectorStore:
    """Supabase-backed persistent vector repository.

    The class name is temporarily retained for compatibility
    with existing application imports.
    """

    def __init__(
        self,
        supabase_url: str,
        service_role_key: str,
        collection_name: str = "enterprise_knowledge",
    ):
        if not supabase_url.strip():
            raise ValueError("Supabase URL cannot be empty.")

        if not service_role_key.strip():
            raise ValueError("Supabase service-role key cannot be empty.")

        if not collection_name.strip():
            raise ValueError("Collection name cannot be empty.")

        self.supabase_url = supabase_url.rstrip("/")
        self.collection_name = collection_name

        self.headers = {
            "apikey": service_role_key,
            "Authorization": f"Bearer {service_role_key}",
            "Content-Type": "application/json",
        }

        self.documents_url = (
            f"{self.supabase_url}/rest/v1/documents"
        )
        self.chunks_url = (
            f"{self.supabase_url}/rest/v1/document_chunks"
        )
        self.rpc_url = (
            f"{self.supabase_url}/rest/v1/rpc/match_document_chunks"
        )

        self.session = requests.Session()
        self.session.headers.update(self.headers)

    @staticmethod
    def _chunk_id(metadata: Mapping[str, Any]) -> str:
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
    ) -> dict[str, Any]:
        return {
            key: value
            for key, value in metadata.items()
            if value is not None
        }

    def add_chunks(
        self,
        chunks: Sequence[Any],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match."
            )

        if not chunks:
            return 0

        rows = []
        documents = {}

        for chunk, embedding in zip(chunks, embeddings):
            text = chunk.text.strip()

            if not text:
                raise ValueError("Cannot index an empty chunk.")

            metadata = self._clean_metadata(chunk.metadata)
            document_id = metadata.get("document_id")

            if not document_id:
                raise ValueError(
                    "Chunk metadata requires document_id."
                )

            vector = [float(value) for value in embedding]

            if not vector:
                raise ValueError("Embedding cannot be empty.")

            if len(vector) != 384:
                raise ValueError(
                    "Expected 384-dimensional embeddings."
                )

            documents[document_id] = {
                "document_id": document_id,
                "file_name": metadata.get("file_name", "Unknown"),
                "file_type": metadata.get("file_type", "Unknown"),
            }

            rows.append({
                "id": self._chunk_id(metadata),
                "document_id": document_id,
                "content": text,
                "metadata": metadata,
                "embedding": vector,
            })

        for document in documents.values():
            response = self.session.post(
                self.documents_url,
                params={"on_conflict": "document_id"},
                headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
                json=document,
                timeout=30,
            )
            response.raise_for_status()

        response = self.session.post(
            self.chunks_url,
            params={"on_conflict": "id"},
            headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
            json=rows,
            timeout=60,
        )
        response.raise_for_status()

        return len(rows)

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_vector = [
            float(value) for value in query_embedding
        ]

        if len(query_vector) != 384:
            raise ValueError(
                "Expected a 384-dimensional query embedding."
            )

        response = self.session.post(
            self.rpc_url,
            json={
                "query_embedding": query_vector,
                "match_count": top_k,
                "filter": where or {},
            },
            timeout=30,
        )
        response.raise_for_status()

        results = response.json()

        return [
            RetrievedChunk(
                id=item["id"],
                text=item["content"],
                metadata=item.get("metadata") or {},
                distance=float(item["distance"]),
            )
            for item in results
        ]

    def delete_document(self, document_id: str) -> int:
        if not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        count_response = self.session.get(
            self.chunks_url,
            params={
                "document_id": f"eq.{document_id}",
                "select": "id",
            },
            headers={"Prefer": "count=exact"},
            timeout=30,
        )
        count_response.raise_for_status()

        content_range = count_response.headers.get(
            "Content-Range", ""
        )
        deleted_count = 0

        if "/" in content_range:
            total = content_range.rsplit("/", 1)[-1]
            if total != "*":
                deleted_count = int(total)

        document_response = self.session.delete(
            self.documents_url,
            params={"document_id": f"eq.{document_id}"},
            timeout=30,
        )
        document_response.raise_for_status()

        return deleted_count

    def list_documents(self) -> list[dict[str, Any]]:
        response = self.session.get(
            self.documents_url,
            params={
                "select": "document_id,file_name,file_type",
                "order": "created_at.desc",
            },
            timeout=30,
        )
        response.raise_for_status()

        documents = response.json()

        for document in documents:
            count_response = self.session.get(
                self.chunks_url,
                params={
                    "document_id": f"eq.{document['document_id']}",
                    "select": "id",
                },
                headers={"Prefer": "count=exact"},
                timeout=30,
            )
            count_response.raise_for_status()

            content_range = count_response.headers.get(
                "Content-Range", ""
            )

            count = 0
            if "/" in content_range:
                total = content_range.rsplit("/", 1)[-1]
                if total != "*":
                    count = int(total)

            document["chunks"] = count

        return documents

    def count(self) -> int:
        response = self.session.get(
            self.chunks_url,
            params={"select": "id"},
            headers={"Prefer": "count=exact"},
            timeout=30,
        )
        response.raise_for_status()

        content_range = response.headers.get(
            "Content-Range", ""
        )

        if "/" not in content_range:
            return 0

        total = content_range.rsplit("/", 1)[-1]

        return 0 if total == "*" else int(total)

    def close(self) -> None:
        self.session.close()
