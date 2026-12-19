
# Enterprise GenAI Knowledge Assistant — Architecture

## 1. High-Level Application Architecture

The application uses a Streamlit frontend, FastAPI backend, Retrieval-Augmented Generation (RAG) pipeline, Supabase PostgreSQL database with pgvector, and configurable LLM providers.

```mermaid
flowchart TB
    U([User])

    subgraph Frontend["Frontend Layer"]
        UI["Streamlit Application"]
        CLIENT["API Client"]
    end

    subgraph Backend["Backend Layer"]
        API["FastAPI REST API"]
        AUTH["API Key Authentication"]
        HEALTH["Public Health Check"]
        DOCS["Document Management"]
        RAG["RAG Pipeline"]
    end

    subgraph Retrieval["Retrieval Layer"]
        EMBED["Sentence Transformers<br/>all-MiniLM-L6-v2<br/>384 dimensions"]
        REST["Supabase REST API"]
        DB[("PostgreSQL<br/>+ pgvector")]
        RPC["match_document_chunks RPC"]
    end

    subgraph Generation["LLM Provider Layer"]
        GROQ["Groq<br/>Primary Provider"]
        GEMINI["Google Gemini<br/>Fallback Provider"]
    end

    VALIDATE["Citation Normalization<br/>and Validation"]
    ANSWER["Grounded Answer<br/>with Source References"]

    U --> UI
    UI --> CLIENT
    CLIENT -->|"X-API-Key"| API

    API --> HEALTH
    API --> AUTH
    AUTH --> DOCS
    AUTH --> RAG

    DOCS --> EMBED
    EMBED --> REST
    REST --> DB

    RAG --> EMBED
    EMBED --> RPC
    RPC --> REST
    REST --> DB
    DB --> REST
    REST --> RPC
    RPC --> RAG

    RAG --> GROQ
    GROQ -. "Transient failure" .-> GEMINI

    GROQ --> VALIDATE
    GEMINI --> VALIDATE

    VALIDATE --> ANSWER
    ANSWER --> API
    API --> CLIENT
    CLIENT --> UI
    UI --> U
```

The health endpoint is public. Document management and question-answering endpoints require API key authentication.

The Supabase service-role credential is held exclusively by the backend and is never exposed to the Streamlit frontend.

## 2. Document Ingestion and Indexing

Uploaded documents are validated, processed, divided into chunks, embedded locally, and stored in Supabase PostgreSQL using pgvector.

```mermaid
flowchart TD
    A([Document Upload])
    B["File Validation"]
    C["Text Extraction"]
    D["Metadata Generation"]
    E["Document ID Assignment"]
    F["Text Chunking"]
    G["Local Embedding Generation"]
    H["Supabase REST API"]
    I[("PostgreSQL documents Table")]
    J[("PostgreSQL document_chunks Table")]
    K["384-Dimensional Vector Storage"]
    L([Document Indexed])

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    H --> J
    J --> K
    K --> L
```

**Supported formats:** PDF, DOCX, TXT, CSV, and XLSX.

**Upload limit:** 10 MB per document.

### Ingestion responsibilities

1. Validate the uploaded file and supported format.
2. Extract text and source metadata.
3. Assign a stable document identifier.
4. Divide extracted content into overlapping chunks.
5. Generate normalized embeddings using Sentence Transformers.
6. Store document information in the `documents` table.
7. Store chunk content, metadata, and embeddings in `document_chunks`.

Document deletion is performed through the backend. The database foreign-key relationship uses `ON DELETE CASCADE` to remove associated chunks when a document is deleted.

## 3. Question Answering Workflow

The RAG pipeline retrieves relevant document chunks through Supabase vector similarity search and generates a grounded answer using the configured LLM provider.

```mermaid
flowchart TD
    A([User Question])
    B["Generate Query Embedding"]
    C["Supabase REST API"]
    D["match_document_chunks RPC"]
    E[("PostgreSQL + pgvector")]
    F{"Relevant Chunks Found?"}
    G["Return Insufficient Information"]
    H["Construct Context-Grounded Prompt"]
    I["Groq Primary LLM"]
    J{"Transient Provider Failure?"}
    K["Google Gemini Fallback"]
    L["Normalize Citations"]
    M{"Citations Valid?"}
    N["Return Grounded Answer"]
    O["Return Citation Validation Error"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> D
    D --> C
    C --> F

    F -- No --> G
    F -- Yes --> H

    H --> I
    I --> J

    J -- No --> L
    J -- Yes --> K
    K --> L

    L --> M
    M -- Yes --> N
    M -- No --> O
```

The fallback provider is attempted only when a configured primary provider encounters a transient failure.

The retrieval function performs cosine-distance-based vector similarity search and returns relevant document chunks with metadata.

Citation normalization and validation are performed before an answer is returned.

If sufficient relevant context is unavailable, the pipeline returns an insufficient-information response rather than intentionally generating an unsupported answer.

## 4. Database Architecture

The application uses Supabase PostgreSQL with the pgvector extension.

### 4.1 Documents table

**Table:** `public.documents`

Stores document-level information.

| Column | Type | Responsibility |
|---|---|---|
| document_id | TEXT | Primary document identifier |
| file_name | TEXT | Original filename |
| file_type | TEXT | Uploaded document format |
| created_at | TIMESTAMPTZ | Document creation timestamp |

### 4.2 Document chunks table

**Table:** `public.document_chunks`

Stores extracted document chunks and their embeddings.

| Column | Type | Responsibility |
|---|---|---|
| id | TEXT | Primary chunk identifier |
| document_id | TEXT | Foreign key to documents |
| content | TEXT | Extracted chunk content |
| metadata | JSONB | Source and document metadata |
| embedding | VECTOR(384) | Semantic embedding |
| created_at | TIMESTAMPTZ | Chunk creation timestamp |

The `document_id` foreign key references `documents.document_id` and uses cascading deletion.

### 4.3 Vector similarity search

**Function:** `public.match_document_chunks`

The PostgreSQL function accepts:

- Query embedding.
- Number of matching chunks.
- Optional metadata filter.

It calculates cosine distance using the pgvector distance operator and returns the closest matching chunks.

An HNSW index supports approximate nearest-neighbour retrieval.

### 4.4 Database security

- Row Level Security is enabled on the document tables.
- Anonymous and authenticated client roles do not receive direct table access.
- The backend accesses Supabase through its service-role credential.
- The service-role key bypasses RLS and must remain confidential.
- Database credentials are stored in backend environment variables.

The current portfolio MVP uses a shared backend credential and does not implement individual user or tenant-level document isolation.

## 5. API Authentication and Communication

The Streamlit frontend communicates with FastAPI through HTTP requests.

Protected requests include the following header:

```http
X-API-Key: YOUR_API_ACCESS_TOKEN
```

The backend validates the supplied token using the configured `API_ACCESS_TOKEN` environment variable.

The comparison uses a constant-time comparison function.

### Endpoint security

| Endpoint | Authentication |
|---|---|
| GET /health | Public |
| POST /documents/upload | Required |
| GET /documents | Required |
| DELETE /documents/{document_id} | Required |
| POST /ask | Required |

The frontend stores its API access token in its server-side environment configuration.

The Supabase service-role credential is never sent to the frontend.

This authentication mechanism is intended for the portfolio MVP and is not a substitute for user identity management or enterprise authorization.

## 6. Technology Responsibilities

| Layer | Technology | Responsibility |
|---|---|---|
| Frontend | Streamlit | User interface and document interaction |
| API | FastAPI | REST endpoints and request handling |
| API Server | Uvicorn | Application serving |
| Authentication | Shared API Key | Protected endpoint access |
| Embeddings | Sentence Transformers | Local semantic vector generation |
| Embedding Model | all-MiniLM-L6-v2 | 384-dimensional embeddings |
| Vector Database | Supabase PostgreSQL | Persistent document and chunk storage |
| Vector Extension | pgvector | Vector similarity operations |
| Database Access | Supabase REST API | Backend database communication |
| Primary LLM | Groq | Answer generation |
| Fallback LLM | Google Gemini | Alternative answer generation |
| Evaluation | RAGAS | RAG answer quality evaluation |
| Observability | Langfuse dependency | Observability integration foundation |
| Testing | Pytest | Automated testing |

## 7. Deployment and Storage Notes

- FastAPI and Streamlit run as separate application processes.
- The frontend communicates with the backend through its configurable `API_BASE_URL`.
- Supabase PostgreSQL provides persistent document and vector storage independently of application hosting.
- pgvector performs semantic similarity operations.
- Embeddings are generated locally using Sentence Transformers.
- LLM generation uses external API providers.
- Environment variables are used for API credentials and application configuration.
- The Supabase service-role key is restricted to the backend.
- The current application is designed for local execution without Docker.

### Planned cloud deployment architecture

| Component | Planned Hosting |
|---|---|
| Streamlit Frontend | Streamlit Community Cloud |
| FastAPI Backend | Render Free |
| PostgreSQL and pgvector | Supabase Free |
| LLM Inference | Free-tier provider APIs |
| Embedding Generation | Local CPU inference |

Cloud deployment and production resource consumption have not yet been verified.

The embedding model's memory requirements must be validated against the selected backend hosting tier before deployment.

Free hosting tiers may have resource quotas, sleeping behaviour, and service restrictions.

## 8. Current Architecture Scope

This architecture represents the current portfolio MVP.

### Implemented and locally verified

- Structured and unstructured document ingestion.
- Local semantic embedding generation.
- Supabase PostgreSQL and pgvector storage.
- Vector similarity retrieval.
- Retrieval-Augmented Generation.
- Citation normalization and validation.
- Groq primary and Gemini fallback provider integration.
- FastAPI REST endpoints.
- Shared API key authentication.
- Streamlit frontend.
- Document upload, listing, and deletion.
- Automated tests.

### Remaining improvements

- Individual user authentication.
- Role-based access control.
- Tenant-level document isolation.
- API rate limiting.
- Stronger security guardrails.
- Expanded retrieval evaluation.
- Production-grade observability and tracing.
- Cloud deployment and resource validation.
- Production scalability and operational monitoring.

The current application is a locally verified portfolio MVP, not a production-certified enterprise deployment.
