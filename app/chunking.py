
from app.metadata import DocumentRecord


def chunk_records(
    records: list[DocumentRecord],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[DocumentRecord]:
    """
    Split extracted document records into overlapping chunks.

    Each output chunk retains the original document metadata and
    receives its own chunk index and character offsets.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    chunks = []
    step = chunk_size - overlap

    for record in records:
        text = record.text.strip()

        if not text:
            continue

        chunk_index = 0

        for start in range(0, len(text), step):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                metadata = record.metadata.copy()
                metadata.update({
                    "chunk_index": chunk_index,
                    "chunk_start": start,
                    "chunk_end": end,
                })

                chunks.append(
                    DocumentRecord(
                        text=chunk_text,
                        metadata=metadata,
                    )
                )
                chunk_index += 1

            if end == len(text):
                break

    return chunks
