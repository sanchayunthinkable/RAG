from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Section:
    heading: str
    text: str
    page: int | None = None


@dataclass
class Chunk:
    chunk_id: str          # "<doc_id>::<ordinal>"
    doc_id: str            # corpus-relative path
    title: str
    section: str
    page: int | None
    text: str              # text that is embedded / indexed (includes title > section header)
    groups: list[str]      # ACL: groups allowed to read this chunk

    def readable_by(self, user_groups: set[str]) -> bool:
        return bool(set(self.groups) & user_groups)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    # per-stage diagnostics, e.g. {"dense_rank": 3, "bm25_rank": 1, "rrf": 0.03, "rerank": 4.2}
    debug: dict = field(default_factory=dict)
