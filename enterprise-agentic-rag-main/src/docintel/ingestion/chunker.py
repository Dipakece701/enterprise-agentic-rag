import re
from typing import List, Tuple

from docintel.schemas import DocumentChunk, DocumentInput


def _split_by_headings(text: str, default_title: str) -> List[Tuple[str, str]]:
    """Split markdown/structured text into (section_title, section_body) pairs."""
    lines = text.splitlines()
    sections: List[Tuple[str, List[str]]] = []
    current_title = default_title
    current_lines: List[str] = []

    for line in lines:
        heading_match = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if heading_match:
            if current_lines:
                sections.append((current_title, current_lines))
                current_lines = []
            current_title = heading_match.group(2).strip()
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_title, current_lines))

    return [(title, "\n".join(body).strip()) for title, body in sections if "\n".join(body).strip()]


def chunk_document(
    doc: DocumentInput,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> List[DocumentChunk]:
    """
    Layout-aware chunker that preserves section headings and tenant metadata.
    """
    sections = _split_by_headings(doc.content, default_title=doc.title)
    chunks: List[DocumentChunk] = []
    chunk_idx = 0

    for section_title, body in sections:
        if len(body) <= chunk_size:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.doc_id}::c{chunk_idx}",
                    doc_id=doc.doc_id,
                    tenant_id=doc.tenant_id,
                    section_title=section_title,
                    text=f"[{section_title}] {body}",
                    metadata={"source": doc.source, "title": doc.title},
                )
            )
            chunk_idx += 1
            continue

        start = 0
        step = max(1, chunk_size - chunk_overlap)
        while start < len(body):
            end = min(len(body), start + chunk_size)
            window = body[start:end].strip()
            if window:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc.doc_id}::c{chunk_idx}",
                        doc_id=doc.doc_id,
                        tenant_id=doc.tenant_id,
                        section_title=section_title,
                        text=f"[{section_title}] {window}",
                        metadata={"source": doc.source, "title": doc.title},
                    )
                )
                chunk_idx += 1
            if end == len(body):
                break
            start += step

    return chunks
