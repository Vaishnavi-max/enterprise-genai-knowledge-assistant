
from pathlib import Path

import pymupdf
import pandas as pd
from docx import Document as WordDocument

from app.metadata import DocumentRecord, build_metadata


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv", ".xlsx"}


class DocumentLoadError(Exception):
    """Raised when a document cannot be extracted."""


def _record(text: str, path: Path, file_type: str,
            location: str) -> DocumentRecord:
    cleaned = text.strip()

    return DocumentRecord(
        text=cleaned,
        metadata=build_metadata(path, file_type, location),
    )


def _load_pdf(path: Path) -> list[DocumentRecord]:
    records = []

    with pymupdf.open(path) as pdf:
        if pdf.is_encrypted:
            raise DocumentLoadError("Encrypted PDFs are not supported.")

        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")

            if text.strip():
                records.append(
                    _record(text, path, "pdf", f"page:{page_number}")
                )

    return records


def _load_docx(path: Path) -> list[DocumentRecord]:
    document = WordDocument(path)
    records = []

    for index, paragraph in enumerate(document.paragraphs, start=1):
        if paragraph.text.strip():
            records.append(
                _record(
                    paragraph.text,
                    path,
                    "docx",
                    f"paragraph:{index}",
                )
            )

    for table_index, table in enumerate(document.tables, start=1):
        for row_index, row in enumerate(table.rows, start=1):
            values = [
                cell.text.strip().replace("\n", " ")
                for cell in row.cells
            ]
            text = " | ".join(value for value in values if value)

            if text.strip():
                records.append(
                    _record(
                        text,
                        path,
                        "docx",
                        f"table:{table_index}:row:{row_index}",
                    )
                )

    return records


def _load_txt(path: Path) -> list[DocumentRecord]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="cp1252")

    if not text.strip():
        return []

    return [_record(text, path, "txt", "document")]


def _load_csv(path: Path) -> list[DocumentRecord]:
    try:
        try:
            dataframe = pd.read_csv(
                path, dtype=str, keep_default_na=False, encoding="utf-8-sig"
            )
        except UnicodeDecodeError:
            dataframe = pd.read_csv(
                path, dtype=str, keep_default_na=False, encoding="cp1252"
            )
    except pd.errors.EmptyDataError:
        return []

    records = []

    for row_number, (_, row) in enumerate(dataframe.iterrows(), start=1):
        values = [
            f"{column}: {value}"
            for column, value in row.items()
            if str(value).strip()
        ]
        text = "\n".join(values)

        if text.strip():
            records.append(
                _record(text, path, "csv", f"row:{row_number}")
            )

    return records


def _load_xlsx(path: Path) -> list[DocumentRecord]:
    workbook = pd.read_excel(
        path,
        sheet_name=None,
        dtype=str,
        keep_default_na=False,
    )

    records = []

    for sheet_name, dataframe in workbook.items():
        for row_number, (_, row) in enumerate(
            dataframe.iterrows(), start=1
        ):
            values = [
                f"{column}: {value}"
                for column, value in row.items()
                if str(value).strip()
            ]
            text = "\n".join(values)

            if text.strip():
                records.append(
                    _record(
                        text,
                        path,
                        "xlsx",
                        f"sheet:{sheet_name}:row:{row_number}",
                    )
                )

    return records


def load_document(file_path: str | Path) -> list[DocumentRecord]:
    """Extract text and source metadata from a supported file."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise DocumentLoadError("The supplied path is not a file.")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported file type: {extension or 'no extension'}"
        )

    loaders = {
        ".pdf": _load_pdf,
        ".docx": _load_docx,
        ".txt": _load_txt,
        ".csv": _load_csv,
        ".xlsx": _load_xlsx,
    }

    try:
        records = loaders[extension](path)
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(
            f"Could not read {path.name}: {exc}"
        ) from exc

    if not records:
        raise DocumentLoadError(
            f"No extractable text found in {path.name}."
        )

    return records
