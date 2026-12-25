"""Section-aware sliding-window chunker.

Chunks never cross a section boundary. Each chunk's indexed text is prefixed with
"Title > Section" so both BM25 and the embedder see where the passage comes from.
"""
from __future__ import annotations

from .models import Chunk, Section


def chunk_sections(
    doc_id: str,
    title: str,
    sections: list[Section],
    groups: list[str],
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for sec in sections:
        words = sec.text.split()
        if not words:
            continue
        header = f"{title} > {sec.heading}" if sec.heading and sec.heading != title else title
        start = 0
        while True:
            window = words[start : start + chunk_size]
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::{len(chunks)}",
                    doc_id=doc_id,
                    title=title,
                    section=sec.heading,
                    page=sec.page,
                    text=f"{header}\n{' '.join(window)}",
                    groups=groups,
                )
            )
            if start + chunk_size >= len(words):
                break
            start += step
    return chunks
