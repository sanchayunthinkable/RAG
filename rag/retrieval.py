"""Retrieval modes used by both the API and the ablation study:

    dense          vector search only
    bm25           keyword search only
    hybrid         dense + BM25 fused with Reciprocal Rank Fusion
    hybrid_rerank  hybrid, then a cross-encoder reranks the fused top-N

ACL filtering happens inside Index.dense_search / Index.bm25_search (pre-ranking).
`guard()` is a second, independent check run on every result list; if it ever drops
something, that is a bug in the primary filter and it is logged as an ACL violation.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from .config import Settings
from .index import Index
from .models import Chunk, Hit

log = logging.getLogger(__name__)
MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


@lru_cache(maxsize=2)
def get_reranker(model_name: str):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name)


def rrf(ranked_lists: list[list[Chunk]], k: int) -> list[tuple[Chunk, float]]:
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for lst in ranked_lists:
        for rank, c in enumerate(lst, start=1):
            scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + 1.0 / (k + rank)
            by_id[c.chunk_id] = c
    return sorted(((by_id[cid], s) for cid, s in scores.items()), key=lambda x: -x[1])


class Retriever:
    def __init__(self, index: Index, settings: Settings):
        self.index = index
        self.s = settings

    def retrieve_unguarded(self, queries: list[str], user_groups: set[str], mode: str, k: int) -> list[Hit]:
        """Retrieve for one or more (rewritten) queries. Multiple queries are RRF-fused."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        n = self.s.candidates
        lists: list[list[Chunk]] = []
        debug: dict[str, dict] = {}
        for q in queries:
            if mode in ("dense", "hybrid", "hybrid_rerank"):
                res = self.index.dense_search(q, user_groups, n)
                lists.append([c for c, _ in res])
                for r, (c, sc) in enumerate(res, 1):
                    debug.setdefault(c.chunk_id, {}).setdefault("dense_rank", r)
            if mode in ("bm25", "hybrid", "hybrid_rerank"):
                res = self.index.bm25_search(q, user_groups, n)
                lists.append([c for c, _ in res])
                for r, (c, sc) in enumerate(res, 1):
                    debug.setdefault(c.chunk_id, {}).setdefault("bm25_rank", r)

        # A single list goes through RRF too: ordering is preserved and scores stay comparable.
        fused = rrf(lists, self.s.rrf_k)
        hits = [Hit(c, s, {**debug.get(c.chunk_id, {}), "rrf": round(s, 5)}) for c, s in fused]

        if mode == "hybrid_rerank" and hits:
            pool = hits[: self.s.rerank_top_n]
            scores = list(get_reranker(self.s.rerank_model).rerank(queries[0], [h.chunk.text for h in pool]))
            for h, sc in zip(pool, scores):
                h.score = float(sc)
                h.debug["rerank"] = round(float(sc), 4)
            hits = sorted(pool, key=lambda h: -h.score)
        return hits[:k]

    @staticmethod
    def guard(hits: list[Hit], user_groups: set[str]) -> list[Hit]:
        safe = [h for h in hits if h.chunk.readable_by(user_groups)]
        if len(safe) != len(hits):
            log.error("ACL VIOLATION: primary filter returned %d unreadable chunks", len(hits) - len(safe))
        return safe

    def retrieve(self, queries: list[str], user_groups: set[str], mode: str | None = None, k: int | None = None) -> list[Hit]:
        mode = mode or self.s.default_mode
        k = k or self.s.top_k
        return self.guard(self.retrieve_unguarded(queries, user_groups, mode, k), user_groups)
