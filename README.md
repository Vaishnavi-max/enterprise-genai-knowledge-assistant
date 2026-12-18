# Enterprise GenAI Knowledge Assistant (EKA)

An enterprise-oriented document intelligence application built with Python, Retrieval-Augmented Generation (RAG), semantic search, and Large Language Models.

[![Python](https://img.shields.io/badge/Python-3.13-blue)]()
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-green)]()
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)]()
[![ChromaDB](https://img.shields.io/badge/Vector%20Database-ChromaDB-purple)]()
[![Tests](https://img.shields.io/badge/Tests-84%20passed-brightgreen)]()

## Overview

The Enterprise GenAI Knowledge Assistant (EKA) is a document intelligence application that allows users to upload documents, build a searchable knowledge base, and ask questions using natural language.

The application extracts text from uploaded documents, divides the content into chunks, generates semantic embeddings, and stores them in a persistent ChromaDB vector database.

When a user asks a question, the RAG pipeline retrieves relevant document content and supplies it to an LLM to generate a context-grounded answer with source references.

The application consists of:

- **FastAPI:** Backend REST API and application services.
- **Streamlit:** Interactive user interface.
- **Sentence Transformers:** Local semantic embedding generation.
- **ChromaDB:** Persistent vector storage and similarity search.
- **Groq:** Primary LLM provider.
- **Google Gemini:** Automatic fallback LLM provider.

This project demonstrates practical GenAI engineering concepts, including document ingestion, semantic retrieval, grounded generation, citation validation, provider fallback, API development, evaluation, and automated testing.

## Key Features

### Document Processing

- Multi-format document ingestion.
- PDF, DOCX, TXT, CSV, and XLSX support.
- Text extraction and document metadata management.
- Configurable text chunking with overlap.
- File validation and upload size restrictions.
- Document-level indexing and deletion.

### Semantic Search and RAG

- Local semantic embeddings using Sentence Transformers.
- Persistent vector storage using ChromaDB.
- Semantic similarity retrieval.
- Context-grounded prompt construction.
- Retrieval-Augmented Generation pipeline.
- Source metadata and citation references.
- Citation normalization and validation.
- Insufficient-information handling to reduce unsupported answers.

### LLM Integration

- Groq API integration using `openai/gpt-oss-20b`.
- Google Gemini API integration as a fallback.
- Common LLM provider abstraction.
- Automatic fallback for transient provider errors.
- Configurable model names.
- Free-tier API provider configuration.

### Backend API

- FastAPI REST API.
- Document upload, listing, and deletion.
- Natural-language question-answering endpoint.
- Application health endpoint.
- Request validation and HTTP error handling.
- Startup and shutdown lifecycle management.

### Frontend

- Interactive Streamlit application.
- Chat-style question-answering interface.
- Document upload and indexing.
- Indexed document listing and deletion.
- Backend API health monitoring.
- Source reference display.
- Chat history management.

### Evaluation and Testing

- Automated unit and integration tests.
- FastAPI endpoint tests.
- Streamlit frontend tests.
- Mocked provider and API tests.
- RAGAS-based answer evaluation.
- Faithfulness and answer relevancy measurements.
- Unanswerable-question abstention evaluation.
- Evaluation checkpoint and error handling.

## Application Screenshots

The following screenshots demonstrate the application's main user workflows.

### 1. Application Home

The main interface displays the assistant, API health status, and question input.

![Enterprise GenAI Knowledge Assistant home screen](docs/screenshots/01-home.png)

### 2. Document Management

Users can upload documents, index them into the knowledge base, view indexed documents, and delete documents.

![Document upload and indexed documents](docs/screenshots/02-document-management.png)

### 3. RAG Answer with Source Citations

The assistant retrieves relevant document content and generates an answer with source references.

![RAG answer and source citations](docs/screenshots/03-rag-answer-citations.png)

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend | FastAPI |
| Frontend | Streamlit |
| API Server | Uvicorn |
| Primary LLM | Groq |
| Primary LLM Model | openai/gpt-oss-20b |
| Fallback LLM | Google Gemini |
| Embedding Framework | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Document Processing | PyMuPDF, python-docx, Pandas, OpenPyXL |
| HTTP Client | Requests |
| Configuration | python-dotenv |
| Testing | Pytest, HTTPX |
| RAG Evaluation | RAGAS |
| Version Control | Git and GitHub |

## Architecture

### High-level application architecture

```text
                  User
                   |
                   v
           Streamlit Frontend
                   |
                   v
             FastAPI Backend
                   |
                   v
               RAG Pipeline
                   |
           +--------+--------+
           |                 |
           v                 v
     Embedding Model    LLM Provider Layer
           |                 |
           v           +-----+------+
       ChromaDB        |            |
     Vector Store      v            v
                     Groq         Gemini
                   Primary       Fallback
           |                 |
           +--------+--------+
                   |
                   v
           Citation Validation
                   |
                   v
        Grounded Answer with Sources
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
ChromaDB Persistent Storage
```

### Question answering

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
Relevant Context Construction
      |
      v
LLM Answer Generation
      |
      v
Citation Normalization
      |
      v
Citation Validation
      |
      v
Grounded Answer with Source References
```

### Detailed Architecture Documentation

The detailed architecture documentation includes the application component diagram, document ingestion workflow, RAG question-answering workflow, and technology responsibilities.

**[View Detailed Architecture →](docs/architecture.md)**

## Evaluation Results

The project includes a RAGAS evaluation dataset containing 10 questions:

- 8 answerable questions.
- 2 unanswerable questions.

The final evaluation report recorded the following results:

| Metric | Result |
|---|---:|
| Average Faithfulness | 72.92% |
| Average Answer Relevancy | 92.45% |
| Abstention Accuracy | 100% |
| Evaluation Questions | 10 |
| Completed Evaluations | 10/10 |

**Evaluation configuration:**

- Primary evaluation provider: Google Gemini.
- Fallback evaluation provider: Groq.
- Evaluation framework: RAGAS.
- Report location: `reports/ragas_evaluation.json`.

These results represent the current evaluation dataset and configuration. They should not be interpreted as a guarantee of performance across arbitrary documents or questions.

## API Endpoints

The FastAPI backend exposes the following REST endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check application readiness |
| POST | `/documents/upload` | Upload and index a document |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{document_id}` | Delete an indexed document |
| POST | `/ask` | Ask a question using the RAG pipeline |

### API documentation

When the backend is running:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### Supported document formats

PDF, DOCX, TXT, CSV, and XLSX.

Maximum upload size: **10 MB**.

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
├── evaluation/
│   └── ragas_evaluator.py
|
├── data/
│   ├── sample_knowledge.txt
│   └── evaluation_dataset.json
|
├── reports/
│   └── ragas_evaluation.json
|
├── tests/
|
├── docs/
│   ├── architecture.md
│   └── screenshots/
│       ├── 01-home.png
│       ├── 02-document-management.png
│       └── 03-rag-answer-citations.png
|
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

Generated data, local vector storage, environment secrets, and temporary evaluation files are excluded from version control where appropriate.

## Getting Started

### Prerequisites

- Python 3.10 or later.
- Git.
- A Groq API key or Google Gemini API key.
- Internet access for API-based LLM generation and initial dependency/model downloads.

### 1. Clone the repository

```bash
git clone https://github.com/Vaishnavi-max/enterprise-knowledge-assistant.git
cd enterprise-knowledge-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows CMD:

```cmd
.venv\Scripts\activate.bat
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file from the example:

Windows CMD:

```cmd
copy .env.example .env
```

Linux or macOS:

```bash
cp .env.example .env
```

Configure your API credentials in `.env`.

Example:

```env
APP_ENV=local

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b

GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.8-flash

EMBEDDING_MODEL=all-MiniLM-L6-v2

CHROMA_DB_PATH=./data/chroma
COLLECTION_NAME=enterprise_knowledge

API_BASE_URL=http://127.0.0.1:8000
```

At least one supported LLM API key must be configured.

When both keys are configured, Groq is attempted first and Gemini is available as the fallback. Fallback is triggered for transient provider failures.

**Security note:** Never commit `.env` or expose API credentials in source code, screenshots, or public repositories. The repository's `.gitignore` excludes environment files other than `.env.example`.

### 5. Start the FastAPI backend

```bash
python -m uvicorn app.main:app --reload
```

The backend will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 6. Start the Streamlit frontend

Open a second terminal and activate the same virtual environment.

Run:

```bash
python -m streamlit run frontend/streamlit_app.py
```

The frontend will be available at:

`http://localhost:8501`

Both the backend and frontend must be running for the complete application to work.

### 7. Run automated tests

Run the complete test suite:

```bash
python -m pytest -q
```

The latest verified test result:

```text
84 passed, 1 warning
```

The warning relates to a dependency deprecation in `langchain-community`, imported by the installed RAGAS dependency stack.

Test coverage includes document processing, embeddings, vector storage, LLM provider behavior, RAG functionality, API endpoints, and frontend behavior.

## Deployment Readiness

The application includes several deployment-oriented capabilities:

- Environment-based API URL configuration.
- Environment-based model and storage configuration.
- Persistent ChromaDB storage.
- FastAPI application lifespan management.
- Application health/readiness endpoint.
- API request validation and error handling.
- Git protection for secrets and generated files.

The current project is designed to run locally without Docker.

For deployment, configure the required environment variables, install dependencies, provide persistent storage for ChromaDB, and run the backend and frontend as separate services.

Docker-based deployment is not currently included.

## Development Roadmap

| Version | Milestone | Status |
|---|---|---|
| v0.1.0 | Project foundation | Complete |
| v0.2.0 | Document ingestion engine | Complete |
| v0.3.0 | Embeddings and ChromaDB | Complete |
| v0.4.0 | RAG pipeline and Groq integration | Complete |
| v0.5.0 | FastAPI backend | Complete |
| v0.6.0 | Streamlit frontend | Complete |
| v0.7.0 | Evaluation and observability foundations | Complete |
| v0.8.0 | Deployment readiness without Docker | Complete |
| v0.9.0 | Documentation and portfolio polish | In progress |

## Current Limitations and Future Improvements

This is a portfolio-oriented MVP, not a production-certified enterprise deployment.

Potential future improvements include:

- Authentication and role-based access control.
- API rate limiting.
- Advanced document-level access permissions.
- Stronger security guardrails.
- Expanded retrieval and evaluation datasets.
- Retrieval-specific quality metrics.
- Improved observability and tracing.
- Cloud deployment and containerization.
- Production scalability and operational monitoring.

## Development Approach

The project is developed incrementally through version-controlled milestones.

Each milestone follows this workflow:

1. Implement functionality.
2. Run automated tests.
3. Review and validate changes.
4. Commit and push changes to GitHub.
5. Update documentation.
6. Create and publish an annotated Git tag.

## Project Status

**Status:** Active Development

**Latest release:** v0.8.0

**Current milestone:** v0.9.0 — Portfolio polish.

The project demonstrates practical engineering skills in Python, GenAI application development, semantic search, RAG architecture, API development, frontend integration, evaluation, and testing.

## Author

Vaishnavi

## License

This project is licensed under the MIT License.
