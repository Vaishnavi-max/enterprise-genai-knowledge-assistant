# Enterprise GenAI Knowledge Assistant

An enterprise-oriented Generative AI knowledge assistant built with Python, semantic search, vector databases, and Retrieval-Augmented Generation (RAG).

## Overview

The Enterprise GenAI Knowledge Assistant (EKA) is a document intelligence application designed to help users retrieve information from structured and unstructured documents using natural language.

The system processes uploaded documents, extracts their content, generates semantic embeddings, and stores them in a persistent vector database. Its RAG pipeline retrieves relevant document context and uses a Large Language Model (LLM) to generate context-grounded answers with source references.

The application provides a Streamlit-based user interface connected to a FastAPI backend, enabling users to upload documents, manage their knowledge base, and ask questions using natural language.

The project demonstrates practical enterprise-oriented GenAI application architecture, including document ingestion, semantic retrieval, LLM integration, API development, frontend development, and automated testing.

## Key Features

### Implemented

**Document Processing**
- Multi-format document ingestion
- PDF, DOCX, TXT, CSV, and XLSX support
- Text extraction and document metadata management
- Configurable text chunking with overlap

**Semantic Search and RAG**
- Local semantic embeddings using Sentence Transformers
- Persistent vector storage using ChromaDB
- Semantic similarity search
- Document-level metadata and retrieval support
- Groq API integration
- LLM provider abstraction
- Retrieval-Augmented Generation (RAG) pipeline
- Context-grounded prompt construction
- Source metadata and citation references
- Insufficient-information fallback
- Citation reference validation
- End-to-end document-to-answer integration testing

**Backend API**
- FastAPI REST API
- Document upload, listing, and deletion endpoints
- Natural-language question-answering endpoint
- Health-check endpoint
- Automated API tests using mocked RAG services

**Frontend**
- Interactive Streamlit application
- Chat-style question-answering interface
- Document upload and indexing through the UI
- Indexed document listing and deletion
- Backend API health monitoring
- Source reference display
- Chat history management
- Clear chat history functionality
- Document list refresh functionality

**Testing**
- Automated unit and integration tests
- FastAPI endpoint tests
- Streamlit frontend tests using AppTest
- Mocked API testing for frontend components

### Planned

- Automated RAG evaluation using RAGAS
- Retrieval and answer quality analysis
- Prompt optimisation
- Additional security guardrails
- Authentication and API rate limiting
- LLM observability using Langfuse
- Docker-based deployment

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend API | FastAPI |
| Frontend | Streamlit |
| LLM Provider | Groq |
| LLM Model | openai/gpt-oss-20b |
| Embedding Model | Sentence Transformers - all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Document Processing | PyMuPDF, python-docx, Pandas, OpenPyXL |
| API Server | Uvicorn |
| HTTP Client | Requests |
| Testing | Pytest, FastAPI TestClient, Streamlit AppTest |
| Evaluation | RAGAS (planned) |
| Observability | Langfuse (planned) |
| Deployment | Docker (planned) |

## Architecture

### Application architecture

```text
Streamlit Frontend
    |
    v
FastAPI REST Backend
    |
    v
RAG Pipeline
    |
    v
Embedding Model
    |
    v
ChromaDB Vector Database
    |
    v
Groq LLM
    |
    v
Grounded Answer with Source References
```

### Document ingestion and indexing

```text
Document Upload
    |
    v
File Validation
    |
    v
Text Extraction
    |
    v
Metadata Generation
    |
    v
Text Chunking
    |
    v
Embedding Generation
    |
    v
ChromaDB Storage
```

### Question answering using RAG

```text
User Question
    |
    v
Query Embedding
    |
    v
Semantic Retrieval
    |
    v
Context Construction
    |
    v
Groq LLM
    |
    v
Citation Validation
    |
    v
Grounded Answer with Source References
```

## API Endpoints

The FastAPI backend exposes the following REST endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API health |
| POST | `/documents/upload` | Upload and index a document |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{document_id}` | Delete a document and its chunks |
| POST | `/ask` | Ask a question using the RAG pipeline |

### API documentation

When the backend is running:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### Supported upload formats

PDF, DOCX, TXT, CSV, and XLSX.

Maximum upload size: 10 MB.

## Project Structure

```text
enterprise-knowledge-assistant/
|
├── app/
│   ├── __init__.py
│   ├── metadata.py
│   ├── loaders.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── llm.py
│   ├── prompts.py
│   ├── rag.py
│   └── main.py
|
├── frontend/
│   ├── __init__.py
│   ├── api_client.py
│   └── streamlit_app.py
|
├── data/
│   └── sample_knowledge.txt
|
├── docs/
|
├── tests/
│   ├── test_loaders.py
│   ├── test_chunking.py
│   ├── test_embeddings.py
│   ├── test_vector_store.py
│   ├── test_llm.py
│   ├── test_prompts.py
│   ├── test_rag.py
│   ├── test_rag_integration.py
│   ├── test_api.py
│   └── test_frontend.py
|
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10 or later
- Git
- Groq API key

### 1. Clone the repository

```bash
git clone https://github.com/Vaishnavi-max/enterprise-genai-knowledge-assistant.git
cd enterprise-genai-knowledge-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and configure your local environment.

Example configuration:

```env
APP_ENV=local

LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b

EMBEDDING_PROVIDER=sentence_transformers
EMBEDDING_MODEL=all-MiniLM-L6-v2

VECTOR_STORE=chroma
CHROMA_DB_PATH=./data/chroma
COLLECTION_NAME=enterprise_knowledge
```

**Important:** Keep your `.env` file private. Never commit API keys or credentials to GitHub.

### 5. Run the FastAPI backend

Open a terminal and run:

```bash
python -m uvicorn app.main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

Open the interactive API documentation:

`http://127.0.0.1:8000/docs`

### 6. Run the Streamlit frontend

Open a second terminal, activate the same virtual environment, and run:

```bash
python -m streamlit run frontend/streamlit_app.py
```

The frontend will be available at:

`http://localhost:8501`

Both the FastAPI backend and Streamlit frontend must be running for the complete application to work.

### 7. Run the automated tests

Run the complete test suite:

```bash
python -m pytest -v
```

The test suite covers:

- Document loading and chunking
- Embedding generation and vector storage
- LLM integration and RAG functionality
- FastAPI endpoints
- Streamlit frontend functionality

The API and frontend tests use mocked services where appropriate. The separate RAG integration test exercises the actual model and Groq integration.

## Project Roadmap

- [x] Project setup and repository initialization
- [x] Multi-format document ingestion
- [x] Document metadata generation
- [x] Text chunking with overlap
- [x] Embedding generation
- [x] ChromaDB vector database integration
- [x] Semantic similarity retrieval
- [x] End-to-end RAG pipeline
- [x] Groq LLM integration
- [x] Citation-grounded answers
- [x] FastAPI REST API
- [x] Streamlit frontend
- [x] Frontend-to-backend integration
- [x] Automated frontend tests
- [ ] Automated RAG evaluation
- [ ] Retrieval quality analysis
- [ ] Security guardrails and authentication
- [ ] LLM observability
- [ ] Docker deployment

## Development Milestones

| Version | Milestone | Status |
|---|---|---|
| v0.1.0 | Project foundation | Completed |
| v0.2.0 | Document ingestion engine | Completed |
| v0.3.0 | Embeddings and ChromaDB vector store | Completed |
| v0.4.0 | RAG pipeline and Groq integration | Completed |
| v0.5.0 | FastAPI backend | Completed |
| v0.6.0 | Streamlit frontend | Implementation and testing completed; release pending |

## Development Approach

The project is developed incrementally through tested and version-controlled milestones.

Each milestone follows this workflow:

1. Implement the functionality.
2. Run and validate automated tests.
3. Review and freeze the implementation.
4. Commit and push changes to GitHub.
5. Update project documentation.
6. Create and publish an annotated Git tag.

## Project Status

**Status:** Active Development

**Completed:** Milestones 1–5 published; Milestone 6 implementation and testing completed.

**Current focus:** Finalising the Streamlit frontend milestone and preparing the v0.6.0 release.

This is a portfolio-oriented engineering project demonstrating practical GenAI application development. Production-grade security, scalability, authentication, and compliance are still under development and are not yet claimed.

## Author

Vaishnavi

## License

This project is licensed under the MIT License.