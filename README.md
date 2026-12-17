# Enterprise GenAI Knowledge Assistant

An enterprise-oriented Generative AI knowledge assistant built with Python, semantic search, vector databases, and Retrieval-Augmented Generation (RAG).

## Overview

The Enterprise GenAI Knowledge Assistant (EKA) is a document intelligence application designed to help users retrieve information from structured and unstructured documents using natural language.

The system processes uploaded documents, extracts their content, generates semantic embeddings, and stores them in a vector database. The planned RAG pipeline will use relevant document context to generate grounded answers with source citations.

The project is being developed as a practical demonstration of enterprise-oriented GenAI application architecture.

## Key Features

### Implemented

- Multi-format document ingestion
- PDF, DOCX, TXT, CSV, and XLSX support
- Text extraction and document metadata management
- Configurable text chunking with overlap
- Local semantic embeddings using Sentence Transformers
- Persistent vector storage using ChromaDB
- Semantic similarity search
- Document-level metadata and retrieval support
- Groq API connectivity verified
- Automated unit tests for ingestion, chunking, embeddings, and vector storage
- Groq LLM integration
- Retrieval-Augmented Generation (RAG) pipeline
- Context-grounded prompt construction
- Source metadata and citation references
- Insufficient-information fallback
- Citation reference validation
- End-to-end document-to-answer integration testing

### Planned

- End-to-end Retrieval-Augmented Generation (RAG)
- Context-grounded answers with source citations
- LLM provider abstraction
- FastAPI REST API
- Streamlit interactive application
- Automated RAG evaluation
- Prompt optimisation
- Security guardrails
- LLM observability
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
| Testing | Pytest |
| Evaluation | RAGAS (planned) |
| Observability | Langfuse (planned) |
| Deployment | Docker (planned) |

## Architecture

Document Upload
→ Text Extraction
→ Chunking
→ Embedding Generation
→ ChromaDB Storage
→ Semantic Retrieval
→ Context Construction
→ Groq LLM
→ Answer with Source Citations

## Project Structure

```text
enterprise-knowledge-assistant/
│
├── app/
│   ├── __init__.py
│   ├── metadata.py
│   ├── loaders.py
│   ├── chunking.py
│   ├── embeddings.py
│   └── vector_store.py
│
├── data/
├── docs/
├── frontend/
├── tests/
│   ├── test_loaders.py
│   ├── test_chunking.py
│   ├── test_embeddings.py
│   └── test_vector_store.py
│
├── .env.example
├── .gitignore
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
pip install -r requirements.txt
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

### 5. Run the tests

```bash
pytest -v
```

The test suite covers document loading, chunking, embedding generation, and vector storage.

## Project Roadmap

- [x] Project setup and repository initialization
- [x] Multi-format document ingestion
- [x] Document metadata generation
- [x] Text chunking with overlap
- [x] Embedding generation
- [x] ChromaDB vector database integration
- [x] Semantic similarity retrieval
- [x] End-to-end RAG pipeline
- [x] LLM integration with retrieval
- [x] Citation-grounded answers
- [ ] FastAPI REST API
- [ ] Streamlit frontend
- [ ] Automated RAG evaluation
- [ ] Security guardrails
- [ ] LLM observability
- [ ] Docker deployment

## Development Approach

The project is being developed incrementally through tested and version-controlled milestones.

Each milestone follows this workflow:

1. Implement the functionality.
2. Run and validate automated tests.
3. Review and freeze the implementation.
4. Commit and push changes to GitHub.
5. Update project documentation and milestone tags.

## Project Status

**Status:** Active Development

**Completed:** Milestones 1–3

**Current Focus:** Building the Retrieval-Augmented Generation pipeline.

This is a portfolio-oriented engineering project demonstrating practical GenAI application development. Features are being implemented and validated incrementally; production-grade security, scalability, and compliance are not yet claimed.

## Author

Vaishnavi

## License

This project is licensed under the MIT License.
