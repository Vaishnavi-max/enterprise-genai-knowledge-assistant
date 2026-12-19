
# Enterprise GenAI Knowledge Assistant (EKA)

An enterprise-oriented document intelligence application built with Python, Retrieval-Augmented Generation (RAG), semantic search, vector databases, and Large Language Models.

[![Python](https://img.shields.io/badge/Python-3.13-blue)]()
[![Backend](https://img.shields.io/badge/Backend-FastAPI-green)]()
[![Frontend](https://img.shields.io/badge/Frontend-Streamlit-red)]()
[![Vector Database](https://img.shields.io/badge/Vector%20Database-Supabase%20%2B%20pgvector-green)]()
[![Tests](https://img.shields.io/badge/Tests-100%20passed-brightgreen)]()

## Overview

The Enterprise GenAI Knowledge Assistant (EKA) is a document intelligence application that allows users to upload documents, build a searchable knowledge base, and ask questions using natural language.

The application extracts text from uploaded documents, divides the content into chunks, generates semantic embeddings locally, and stores them in a persistent Supabase PostgreSQL database using pgvector.

When a user asks a question, the RAG pipeline generates a query embedding, retrieves relevant document content through vector similarity search, and supplies the retrieved context to an LLM to generate a grounded answer with source references.

The application consists of:

- **FastAPI:** Backend REST API and application services.
- **Streamlit:** Interactive user interface.
- **Sentence Transformers:** Local semantic embedding generation.
- **Supabase PostgreSQL + pgvector:** Persistent vector storage and similarity search.
- **Groq:** Primary LLM provider.
- **Google Gemini:** Fallback LLM provider.

This project demonstrates practical GenAI engineering concepts, including document ingestion, embedding generation, vector retrieval, grounded generation, citation validation, provider fallback, API security, evaluation, and automated testing.

## Key Features

### Document Processing

- Multi-format document ingestion.
- PDF, DOCX, TXT, CSV, and XLSX support.
- Text extraction and document metadata management.
- Configurable text chunking with overlap.
- File validation and upload size restrictions.
- Document-level indexing and deletion.
- Stable document and chunk identifiers.

### Semantic Search and RAG

- Local semantic embeddings using Sentence Transformers.
- `all-MiniLM-L6-v2` embedding model.
- 384-dimensional embeddings.
- Persistent vector storage using Supabase PostgreSQL and pgvector.
- Cosine similarity-based vector retrieval.
- Metadata-filtered retrieval.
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
- Public health endpoint.
- API key authentication for protected endpoints.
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
- Configurable backend API URL.
- 10 MB upload restriction.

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
| Programming Language | Python 3.13 |
| Backend | FastAPI |
| Frontend | Streamlit |
| API Server | Uvicorn |
| Primary LLM | Groq |
| Primary LLM Model | openai/gpt-oss-20b |
| Fallback LLM | Google Gemini |
| Embedding Framework | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Dimensions | 384 |
| Vector Database | Supabase PostgreSQL |
| Vector Extension | pgvector |
| Vector Database Access | Supabase REST API |
| Document Processing | PyMuPDF, python-docx, Pandas, OpenPyXL |
| HTTP Client | Requests |
| Configuration | python-dotenv |
| Testing | Pytest, HTTPX |
| RAG Evaluation | RAGAS |
| Observability Dependency | Langfuse |
| Version Control | Git and GitHub |

## Architecture

### High-level application architecture

```text
                         User
                          |
                          v
                  Streamlit Frontend
                          |
                   X-API-Key Header
                          |
                          v
                    FastAPI Backend
                          |
                          v
                     RAG Pipeline
                          |
                +---------+---------+
                |                   |
                v                   v
          Embedding Model     LLM Provider Layer
                |                   |
                v             +-----+------+
          Supabase REST       |            |
                |             v            v
                v           Groq         Gemini
          PostgreSQL       Primary      Fallback
           + pgvector
                |                   |
                +---------+---------+
                          |
                          v
                 Citation Validation
                          |
                          v
                Grounded Answer
                  with Sources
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
             Supabase REST API
                    |
                    v
          PostgreSQL + pgvector
                    |
                    v
             Persistent Storage
```

### Question answering

```text
                User Question
                      |
                      v
                Query Embedding
                      |
                      v
              Supabase RPC Request
                      |
                      v
              Vector Similarity Search
                      |
                      v
             Relevant Context Retrieval
                      |
                      v
             Context Construction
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
              Grounded Answer
                with Sources
```

### Database architecture

The application uses Supabase PostgreSQL with the pgvector extension.

The database contains two primary tables:

**`documents`**

Stores document-level information:

- `document_id`
- `file_name`
- `file_type`
- `created_at`

**`document_chunks`**

Stores individual document chunks and their embeddings:

- `id`
- `document_id`
- `content`
- `metadata`
- `embedding`
- `created_at`

The `document_chunks` table uses a 384-dimensional vector column.

An HNSW index supports approximate nearest-neighbour similarity search.

The `match_document_chunks` PostgreSQL function performs vector similarity retrieval using cosine distance.

Database access is performed through the Supabase REST API using backend-held service-role credentials.

Row Level Security is enabled on the database tables. The backend uses the Supabase service-role key, which bypasses RLS. This credential must never be exposed to the frontend or committed to source control.

### Detailed Architecture Documentation

The detailed architecture documentation includes the application component diagram, document ingestion workflow, RAG question-answering workflow, and technology responsibilities.

**[View Detailed Architecture →](docs/architecture.md)**

## Evaluation Results

The project includes a RAGAS evaluation dataset containing 10 questions:

- 8 answerable questions.
- 2 unanswerable questions.

The recorded evaluation report contains the following results:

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

These results represent the recorded evaluation dataset and configuration. They should not be interpreted as a guarantee of performance across arbitrary documents or questions.

## API Endpoints

The FastAPI backend exposes the following REST endpoints:

| Method | Endpoint | Authentication |
|---|---|---|
| GET | `/health` | Public |
| POST | `/documents/upload` | API key required |
| GET | `/documents` | API key required |
| DELETE | `/documents/{document_id}` | API key required |
| POST | `/ask` | API key required |

Protected endpoints require the following HTTP header:

```http
X-API-Key: YOUR_API_ACCESS_TOKEN
```

The API key is configured through the `API_ACCESS_TOKEN` environment variable.

The health endpoint remains publicly accessible.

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
├── requirements-deploy.txt
└── README.md
```

Generated data, environment secrets, and temporary files are excluded from version control where appropriate.

## Getting Started

### Prerequisites

- Python 3.10 or later.
- Git.
- A Supabase project with the pgvector extension and database schema configured.
- A Groq API key or Google Gemini API key.
- Internet access for API-based LLM generation, database access, and initial dependency/model downloads.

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

For local development:

```bash
python -m pip install -r requirements.txt
```

For deployment-oriented installation:

```bash
python -m pip install -r requirements-deploy.txt
```

### 4. Configure environment variables

Create a local `.env` file from the example.

Windows CMD:

```cmd
copy .env.example .env
```

Linux or macOS:

```bash
cp .env.example .env
```

Configure the required credentials in `.env`.

Example:

```env
# Application
APP_ENV=local

# Primary LLM provider
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b

# Fallback LLM provider
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.8-flash

# Embeddings
EMBEDDING_MODEL=all-MiniLM-L6-v2

# Supabase vector database
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_SERVICE_ROLE_KEY=your_supabase_service_role_key

# API authentication
API_ACCESS_TOKEN=your_long_random_secret

# Database collection configuration
COLLECTION_NAME=enterprise_knowledge

# Frontend-to-backend API URL
API_BASE_URL=http://127.0.0.1:8000
```

At least one supported LLM API key must be configured.

When both LLM provider keys are configured, Groq is attempted first and Gemini is available as the fallback. Fallback is triggered for transient provider failures.

The Supabase service-role key must remain on the backend.

The API access token must be a long, randomly generated secret. For local development, the same token must be available to the backend and Streamlit frontend.

**Security note:** Never commit `.env` or expose API credentials in source code, screenshots, or public repositories. The repository's `.gitignore` excludes environment files other than `.env.example`.

### 5. Configure Supabase

Create a Supabase project and enable the pgvector extension.

The database must contain:

- `public.documents`
- `public.document_chunks`
- `public.match_document_chunks`

The vector column must use 384 dimensions to match the configured embedding model.

The backend requires:

- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`

The SQL schema and vector search function must be configured before starting the application.

### 6. Start the FastAPI backend

```bash
python -m uvicorn app.main:app --reload
```

The backend will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 7. Start the Streamlit frontend

Open a second terminal and activate the same virtual environment.

Run:

```bash
python -m streamlit run frontend/streamlit_app.py
```

The frontend will be available at:

`http://localhost:8501`

Both the backend and frontend must be running for the complete local application to work.

### 8. Run automated tests

Run the complete test suite:

```bash
python -m pytest -v
```

Latest verified result:

```text
100 passed, 1 warning
```

The warning relates to a `langchain-community` deprecation in the installed RAGAS dependency stack.

Test coverage includes:

- Document processing.
- Chunking and metadata.
- Embedding generation.
- Vector storage and retrieval.
- LLM provider behavior.
- RAG functionality.
- Citation validation.
- API authentication.
- FastAPI endpoints.
- Frontend behavior.

## Deployment Readiness

The application includes several deployment-oriented capabilities:

- Environment-based API URL configuration.
- Environment-based model and database configuration.
- Persistent Supabase PostgreSQL vector storage.
- FastAPI application lifespan management.
- Public application health endpoint.
- API key authentication for protected endpoints.
- API request validation and error handling.
- Git protection for secrets and generated files.
- Separate backend and frontend applications.

### Planned hosting architecture

The intended zero-monthly-cost MVP deployment architecture is:

| Component | Planned Hosting |
|---|---|
| Streamlit Frontend | Streamlit Community Cloud |
| FastAPI Backend | Render Free |
| PostgreSQL + pgvector | Supabase Free |
| LLM Inference | Free-tier provider APIs |
| Embedding Generation | Local CPU inference |

Cloud deployment is not yet verified.

Free-tier hosting has resource limits, sleeping behavior, quotas, and possible service restrictions. The embedding model's memory consumption must be validated against the selected backend hosting tier before deployment.

The application is currently developed and tested locally without Docker.

Docker-based deployment is not currently included.

## Development Roadmap

| Version | Milestone | Status |
|---|---|---|
| v0.1.0 | Project foundation | Complete |
| v0.2.0 | Document ingestion engine | Complete |
| v0.3.0 | Embeddings and vector storage foundation | Complete |
| v0.4.0 | RAG pipeline and Groq integration | Complete |
| v0.5.0 | FastAPI backend | Complete |
| v0.6.0 | Streamlit frontend | Complete |
| v0.7.0 | Evaluation and observability foundations | Complete |
| v0.8.0 | Deployment readiness foundations | Complete |
| v0.9.0 | Documentation and portfolio polish | Complete |
| v0.9.1 | Supabase migration and API authentication | Complete |
| v1.0.0 | Cloud-deployed MVP and final portfolio release | Planned |

## Current Limitations and Future Improvements

This is a portfolio-oriented MVP, not a production-certified enterprise deployment.

Known limitations and potential improvements include:

- Authentication is currently based on a shared API access token, not individual user identities.
- Role-based access control is not implemented.
- Per-user and tenant-level document isolation is not implemented.
- API rate limiting requires further implementation.
- Advanced document-level access permissions are not implemented.
- Stronger security guardrails can be added.
- Retrieval and evaluation datasets can be expanded.
- Retrieval-specific quality metrics can be introduced.
- Observability and tracing require further integration and verification.
- Cloud deployment and production resource testing remain pending.
- Production scalability and operational monitoring require further work.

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

**Latest release:** v0.9.1

**Current milestone:** Cloud deployment preparation.

**Latest verified test result:** 100 passed, 1 warning.

The application has been tested locally with Supabase-backed document ingestion, vector retrieval, question answering, citation references, API authentication, and document deletion.

Cloud deployment remains pending.

The project demonstrates practical engineering skills in Python, GenAI application development, semantic search, RAG architecture, vector databases, API development, frontend integration, evaluation, testing, and deployment preparation.

## Author

Vaishnavi

## License

This project is licensed under the MIT License.
