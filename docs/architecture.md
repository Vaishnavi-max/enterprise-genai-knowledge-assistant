# Enterprise GenAI Knowledge Assistant — Architecture

## 1. High-Level Application Architecture

The application uses a Streamlit frontend, FastAPI backend, RAG pipeline, persistent ChromaDB vector store, and configurable LLM providers.

```mermaid
flowchart TB
    U([User])

    subgraph Frontend["Frontend Layer"]
        UI["Streamlit Application"]
        CLIENT["API Client"]
    end

    subgraph Backend["Backend Layer"]
        API["FastAPI REST API"]
        HEALTH["Health Check"]
        DOCS["Document Management"]
        RAG["RAG Pipeline"]
    end

    subgraph Retrieval["Retrieval Layer"]
        EMBED["Sentence Transformers<br/>all-MiniLM-L6-v2"]
        DB[("ChromaDB<br/>Persistent Vector Store")]
    end

    subgraph Generation["LLM Provider Layer"]
        GROQ["Groq<br/>Primary Provider"]
        GEMINI["Google Gemini<br/>Fallback Provider"]
    end

    VALIDATE["Citation Normalization<br/>and Validation"]
    ANSWER["Grounded Answer<br/>with Source References"]

    U --> UI
    UI --> CLIENT
    CLIENT --> API

    API --> HEALTH
    API --> DOCS
    API --> RAG

    RAG --> EMBED
    EMBED --> DB
    DB --> RAG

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

## 2. Document Ingestion and Indexing

Uploaded documents are validated, processed, divided into chunks, embedded locally, and stored in ChromaDB.

```mermaid
flowchart TD
    A([Document Upload])
    B["File Validation"]
    C["Text Extraction"]
    D["Metadata Generation"]
    E["Text Chunking"]
    F["Local Embedding Generation"]
    G[("ChromaDB Persistent Storage")]
    H([Document Indexed])

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
```

**Supported formats:** PDF, DOCX, TXT, CSV, and XLSX.

**Upload limit:** 10 MB per document.

## 3. Question Answering Workflow

The RAG pipeline retrieves relevant document chunks and generates a grounded answer using the configured LLM provider.

```mermaid
flowchart TD
    A([User Question])
    B["Generate Query Embedding"]
    C["Semantic Similarity Search"]
    D[("ChromaDB")]
    E{"Relevant Chunks Found?"}
    F["Return Insufficient Information"]
    G["Construct Context-Grounded Prompt"]
    H["Groq Primary LLM"]
    I{"Transient Provider Failure?"}
    J["Google Gemini Fallback"]
    K["Normalize Citations"]
    L{"Citations Valid?"}
    M["Return Grounded Answer"]
    N["Return Citation Validation Error"]

    A --> B
    B --> C
    C --> D
    D --> E

    E -- No --> F
    E -- Yes --> G

    G --> H
    H --> I

    I -- No --> K
    I -- Yes --> J
    J --> K

    K --> L
    L -- Yes --> M
    L -- No --> N
```

The fallback provider is attempted only when a configured primary provider encounters a transient failure. Citation validation is performed before an answer is returned.

## 4. Technology Responsibilities

| Layer | Technology | Responsibility |
|---|---|---|
| Frontend | Streamlit | User interface and document interaction |
| API | FastAPI | REST endpoints and request handling |
| API Server | Uvicorn | Application serving |
| Embeddings | Sentence Transformers | Local semantic vector generation |
| Vector Store | ChromaDB | Persistent vector storage and retrieval |
| Primary LLM | Groq | Answer generation |
| Fallback LLM | Google Gemini | Alternative answer generation |
| Evaluation | RAGAS | RAG answer quality evaluation |
| Testing | Pytest | Automated testing |

## 5. Deployment and Storage Notes

- FastAPI and Streamlit run as separate application processes.
- The frontend communicates with the backend through its configurable `API_BASE_URL`.
- ChromaDB uses persistent local storage configured through `CHROMA_DB_PATH`.
- Embeddings are generated locally using Sentence Transformers.
- LLM generation uses external API providers.
- Environment variables are used for API credentials and application configuration.
- The current application is designed for local execution without Docker.

## 6. Current Architecture Scope

This architecture represents the current portfolio MVP.

Authentication, role-based access control, distributed vector storage, production-grade deployment infrastructure, and enterprise-scale monitoring are not currently implemented.
