"""Relevance labels and retrieval metrics.

Labels are (doc, quote) pairs instead of chunk ids, so the same golden set stays valid
across chunk sizes: a retrieved chunk satisfies a label when it comes from that doc and
contains the quote (case/whitespace-insensitive). Keep quotes short (< ~20 words) so
they rarely straddle a chunk boundary.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from rag.models import Chunk

_WS = re.compile(r"\s+")


def norm(s: str) -> str:
    return _WS.sub(" ", s.lower()).strip()


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def satisfies(chunk: Chunk, label: dict) -> bool:
    if chunk.doc_id != label["doc"]:
        return False
    q = label.get("quote")
    return True if not q else norm(q) in norm(chunk.text)


def is_relevant(chunk: Chunk, labels: list[dict]) -> bool:
    return any(satisfies(chunk, lab) for lab in labels)


def recall_at_k(chunks: list[Chunk], labels: list[dict], k: int) -> float:
    """Fraction of labeled passages found in the top-k."""
    if not labels:
        return float("nan")
    top = chunks[:k]
    return sum(any(satisfies(c, lab) for c in top) for lab in labels) / len(labels)


def reciprocal_rank(chunks: list[Chunk], labels: list[dict]) -> float:
    for i, c in enumerate(chunks, start=1):
        if is_relevant(c, labels):
            return 1.0 / i
    return 0.0


def mean(xs) -> float:
    xs = [x for x in xs if x == x]  # drop NaN
    return sum(xs) / len(xs) if xs else float("nan")
