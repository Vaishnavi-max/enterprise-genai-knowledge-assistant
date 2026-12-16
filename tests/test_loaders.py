
import pymupdf
import pandas as pd
import pytest
from docx import Document as WordDocument

from app.loaders import load_document, DocumentLoadError


@pytest.fixture
def sample_files(tmp_path):
    files = {}

    # TXT
    txt = tmp_path / "sample.txt"
    txt.write_text("Enterprise knowledge assistant", encoding="utf-8")
    files["txt"] = txt

    # PDF
    pdf = tmp_path / "sample.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "PDF extraction test")
        document.save(pdf)
    files["pdf"] = pdf

    # DOCX
    docx = tmp_path / "sample.docx"
    word = WordDocument()
    word.add_paragraph("DOCX extraction test")
    word.add_table(rows=1, cols=2)
    word.tables[0].cell(0, 0).text = "Department"
    word.tables[0].cell(0, 1).text = "Finance"
    word.save(docx)
    files["docx"] = docx

    # CSV
    csv = tmp_path / "sample.csv"
    pd.DataFrame({
        "Name": ["Alice", "Bob"],
        "Department": ["HR", "IT"],
    }).to_csv(csv, index=False)
    files["csv"] = csv

    # XLSX
    xlsx = tmp_path / "sample.xlsx"
    pd.DataFrame({
        "Name": ["Charlie"],
        "Department": ["Finance"],
    }).to_excel(xlsx, index=False, sheet_name="Employees")
    files["xlsx"] = xlsx

    return files


@pytest.mark.parametrize("file_type", ["txt", "pdf", "docx", "csv", "xlsx"])
def test_load_supported_formats(sample_files, file_type):
    records = load_document(sample_files[file_type])

    assert len(records) > 0
    assert all(record.text.strip() for record in records)
    assert all(record.metadata["file_type"] == file_type
               for record in records)
    assert all(record.metadata["file_name"] == sample_files[file_type].name
               for record in records)
    assert all("document_id" in record.metadata for record in records)
    assert all("source_location" in record.metadata for record in records)


def test_pdf_preserves_page_number(sample_files):
    records = load_document(sample_files["pdf"])

    assert records[0].metadata["source_location"] == "page:1"


def test_docx_extracts_table_content(sample_files):
    records = load_document(sample_files["docx"])

    assert any("Finance" in record.text for record in records)
    assert any("table:" in record.metadata["source_location"]
               for record in records)


def test_csv_preserves_row_number(sample_files):
    records = load_document(sample_files["csv"])

    assert records[0].metadata["source_location"] == "row:1"


def test_xlsx_preserves_sheet_and_row(sample_files):
    records = load_document(sample_files["xlsx"])

    assert records[0].metadata["source_location"] == (
        "sheet:Employees:row:1"
    )


def test_empty_text_file_raises_error(tmp_path):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")

    with pytest.raises(DocumentLoadError):
        load_document(empty_file)


def test_unsupported_file_raises_error(tmp_path):
    file_path = tmp_path / "sample.exe"
    file_path.write_text("not supported")

    with pytest.raises(DocumentLoadError):
        load_document(file_path)


def test_missing_file_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.txt")
