
import pytest

from app.metadata import DocumentRecord
from app.chunking import chunk_records


def test_text_is_split_into_overlapping_chunks():
    text = "A" * 2500
    record = DocumentRecord(
        text=text,
        metadata={
            "document_id": "test-document",
            "file_name": "sample.txt",
            "file_type": "txt",
            "source_location": "document",
        },
    )

    chunks = chunk_records(
        [record],
        chunk_size=1000,
        overlap=200,
    )

    assert len(chunks) == 3
    assert len(chunks[0].text) == 1000
    assert len(chunks[1].text) == 1000
    assert chunks[0].text[-200:] == chunks[1].text[:200]


def test_chunk_metadata_is_preserved():
    record = DocumentRecord(
        text="Knowledge assistant test content",
        metadata={
            "document_id": "abc123",
            "file_name": "policy.pdf",
            "file_type": "pdf",
            "source_location": "page:2",
        },
    )

    chunks = chunk_records([record], chunk_size=100, overlap=10)

    assert chunks[0].metadata["document_id"] == "abc123"
    assert chunks[0].metadata["file_name"] == "policy.pdf"
    assert chunks[0].metadata["source_location"] == "page:2"
    assert chunks[0].metadata["chunk_index"] == 0


def test_invalid_chunk_size_raises_error():
    with pytest.raises(ValueError):
        chunk_records([], chunk_size=0)


def test_invalid_overlap_raises_error():
    with pytest.raises(ValueError):
        chunk_records([], chunk_size=100, overlap=100)


def test_empty_records_are_skipped():
    record = DocumentRecord(text="   ", metadata={})

    assert chunk_records([record]) == []
