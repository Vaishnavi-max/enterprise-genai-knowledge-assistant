from dotenv import load_dotenv
from dataclasses import dataclass, field
from typing import Any
import os

from app.embeddings import SentenceTransformerEmbeddings
from app.llm import LLMProvider, create_llm_provider
from app.prompts import (
    SYSTEM_PROMPT,
    build_rag_prompt,
    normalize_citations,
    validate_citations,
)
from app.vector_store import SupabaseVectorStore


INSUFFICIENT_INFORMATION = (
    "I could not find sufficient information in the indexed "
    "documents to answer this question."
)


@dataclass
class RAGResponse:
    answer: str
    sources: list[dict[str, Any]]
    retrieved_chunks: int
    retrieved_contexts: list[str] = field(default_factory=list)


class RAGPipeline:
    """Coordinate semantic retrieval and grounded answer generation."""

    def __init__(
        self,
        embeddings: SentenceTransformerEmbeddings,
        vector_store: SupabaseVectorStore,
        llm: LLMProvider,
        top_k: int = 5,
    ):
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        self.embeddings = embeddings
        self.vector_store = vector_store
        self.llm = llm
        self.top_k = top_k

    def answer(self, question: str) -> RAGResponse:
        """Retrieve relevant chunks and generate a grounded answer."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        query_embedding = self.embeddings.embed_query(
            question.strip()
        )

        chunks = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=self.top_k,
        )

        if not chunks:
            return RAGResponse(
                answer=INSUFFICIENT_INFORMATION,
                sources=[],
                retrieved_chunks=0,
            )

        retrieved_contexts = [
            chunk.text for chunk in chunks
        ]

        prompt, sources = build_rag_prompt(
            question=question,
            chunks=chunks,
        )

        generated_answer = self.llm.generate(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            max_tokens=600,
            temperature=0.2,
        )

        generated_answer = normalize_citations(generated_answer)

        if not validate_citations(generated_answer, sources):
            return RAGResponse(
                answer=(
                    "The generated answer contained invalid source citations "
                    "and could not be verified. Please try asking again."
                ),
                sources=[],
                retrieved_chunks=len(chunks),
                retrieved_contexts=retrieved_contexts,
            )

        return RAGResponse(
            answer=generated_answer,
            sources=sources,
            retrieved_chunks=len(chunks),
            retrieved_contexts=retrieved_contexts,
        )


def create_rag_pipeline() -> RAGPipeline:
    """Create a pipeline using configured LLM providers and Supabase."""

    load_dotenv()

    embeddings = SentenceTransformerEmbeddings(
        model_name=os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
    )

    supabase_url = os.getenv("SUPABASE_URL")
    supabase_service_role_key = os.getenv(
        "SUPABASE_SERVICE_ROLE_KEY"
    )

    if not supabase_url or not supabase_service_role_key:
        raise ValueError(
            "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY "
            "must be configured."
        )

    vector_store = SupabaseVectorStore(
        supabase_url=supabase_url,
        service_role_key=supabase_service_role_key,
        collection_name=os.getenv(
            "COLLECTION_NAME",
            "enterprise_knowledge",
        ),
    )

    llm = create_llm_provider()

    return RAGPipeline(
        embeddings=embeddings,
        vector_store=vector_store,
        llm=llm,
    )