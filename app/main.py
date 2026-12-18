
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.chunking import chunk_records
from app.loaders import DocumentLoadError, load_document
from app.rag import create_rag_pipeline


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv", ".xlsx"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize application resources and clean them up on shutdown."""

    app.state.rag_pipeline = None

    try:
        app.state.rag_pipeline = create_rag_pipeline()
        yield
    finally:
        app.state.rag_pipeline = None


app = FastAPI(
    title="Enterprise GenAI Knowledge Assistant",
    description="Document intelligence API powered by RAG.",
    version="0.8.0",
    lifespan=lifespan,
)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class SourceResponse(BaseModel):
    citation: str
    chunk_id: str
    document_id: str | None
    file_name: str
    file_type: str
    source_location: str
    distance: float


class QuestionResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    retrieved_chunks: int


class UploadResponse(BaseModel):
    message: str
    document_id: str
    file_name: str
    chunks_created: int


class DocumentResponse(BaseModel):
    document_id: str
    file_name: str
    file_type: str
    chunks: int


def get_pipeline():
    """Return the initialized RAG pipeline or report that it is unavailable."""

    pipeline = getattr(app.state, "rag_pipeline", None)

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="The knowledge assistant is not ready. Please try again later.",
        )

    return pipeline


@app.get("/health")
def health_check():
    """Report whether the application has initialized its RAG pipeline."""

    pipeline = getattr(app.state, "rag_pipeline", None)

    if pipeline is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "service": "Enterprise GenAI Knowledge Assistant",
                "detail": "The RAG pipeline has not been initialized.",
            },
        )

    return {
        "status": "healthy",
        "service": "Enterprise GenAI Knowledge Assistant",
    }


@app.post("/documents/upload", response_model=UploadResponse)
def upload_document(file: UploadFile = File(...)):
    """Upload, process, embed, and index a document."""

    original_name = (file.filename or "").replace("\\", "/")
    safe_filename = Path(original_name).name

    if not safe_filename:
        raise HTTPException(
            status_code=400,
            detail="A valid filename is required.",
        )

    extension = Path(safe_filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {extension or 'unknown'}",
        )

    try:
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)

        if file_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        if file_size > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="File exceeds the 10 MB upload limit.",
            )

        with tempfile.TemporaryDirectory(
            prefix="eka_upload_"
        ) as temp_directory:

            temp_path = Path(temp_directory) / safe_filename

            with temp_path.open("wb") as destination:
                shutil.copyfileobj(file.file, destination)

            # Extract document content.
            records = load_document(temp_path)

            # Split extracted records into chunks.
            chunks = chunk_records(records)

            if not chunks:
                raise HTTPException(
                    status_code=422,
                    detail="No usable text chunks were generated.",
                )

            pipeline = get_pipeline()

            # Generate local embeddings.
            vectors = pipeline.embeddings.embed_documents(
                [chunk.text for chunk in chunks]
            )

            # Persist chunks and embeddings in ChromaDB.
            stored_count = pipeline.vector_store.add_chunks(
                chunks,
                vectors,
            )

            document_id = chunks[0].metadata["document_id"]

            return UploadResponse(
                message="Document uploaded and indexed successfully.",
                document_id=document_id,
                file_name=safe_filename,
                chunks_created=stored_count,
            )

    except HTTPException:
        raise

    except DocumentLoadError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the document.",
        ) from exc

    finally:
        file.file.close()


@app.get("/documents", response_model=list[DocumentResponse])
def list_documents():
    """List documents currently indexed in ChromaDB."""

    try:
        pipeline = get_pipeline()
        collection = pipeline.vector_store.collection

        results = collection.get(include=["metadatas"])

        documents: dict[str, dict[str, Any]] = {}

        for metadata in results["metadatas"] or []:
            if not metadata:
                continue

            document_id = metadata.get("document_id")

            if not document_id:
                continue

            if document_id not in documents:
                documents[document_id] = {
                    "document_id": document_id,
                    "file_name": metadata.get("file_name", "Unknown"),
                    "file_type": metadata.get("file_type", "Unknown"),
                    "chunks": 0,
                }

            documents[document_id]["chunks"] += 1

        return list(documents.values())

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve indexed documents.",
        ) from exc


@app.delete("/documents/{document_id}")
def delete_document(document_id: str):
    """Delete all indexed chunks belonging to a document."""

    try:
        pipeline = get_pipeline()

        deleted_count = pipeline.vector_store.delete_document(
            document_id
        )

        if deleted_count == 0:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

        return {
            "message": "Document deleted successfully.",
            "document_id": document_id,
            "chunks_deleted": deleted_count,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not delete the document.",
        ) from exc


@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):
    """Ask a question using the indexed knowledge repository."""

    try:
        pipeline = get_pipeline()
        result = pipeline.answer(request.question)

        return QuestionResponse(
            answer=result.answer,
            sources=result.sources,
            retrieved_chunks=result.retrieved_chunks,
        )

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question.",
        ) from exc
