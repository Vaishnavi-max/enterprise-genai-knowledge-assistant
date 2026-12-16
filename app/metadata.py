
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any


@dataclass
class DocumentRecord:
    text: str
    metadata: dict[str, Any]


def build_metadata(
    path: Path,
    file_type: str,
    source_location: str,
) -> dict[str, Any]:
    """Build consistent metadata for an extracted document section."""

    resolved_path = str(path.resolve())

    return {
        "document_id": sha256(resolved_path.encode("utf-8")).hexdigest(),
        "file_name": path.name,
        "file_type": file_type.lower(),
        "source_location": source_location,
    }
