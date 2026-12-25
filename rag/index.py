"""Index layer: SQLite metadata/ACL store + Qdrant (embedded) dense index + in-memory BM25.

One Index lives in one directory, so ablations (e.g. different chunk sizes) just use
different directories. Qdrant local mode locks its directory: only one process may
open an index at a time (stop the API before running evals on the same index dir).
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from .models import Chunk

COLLECTION = "chunks"
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by for from has have how i in is it of on or that the this to was what when where "
    "which who why will with do does can my our we you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@lru_cache(maxsize=4)
def get_embedder(model_name: str):
    from fastembed import TextEmbedding

    return TextEmbedding(model_name)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (
  doc_id TEXT PRIMARY KEY, title TEXT, fingerprint TEXT, groups TEXT, n_chunks INTEGER
);
CREATE TABLE IF NOT EXISTS chunks (
  chunk_id TEXT PRIMARY KEY, doc_id TEXT, ord INTEGER, title TEXT, section TEXT,
  page INTEGER, text TEXT, groups TEXT
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
"""


class Index:
    def __init__(self, index_dir: Path, embed_model: str):
        index_dir.mkdir(parents=True, exist_ok=True)
        self.dir = index_dir
        self.embed_model = embed_model
        self._lock = threading.RLock()
        self.db = sqlite3.connect(index_dir / "meta.db", check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.qdrant = QdrantClient(path=str(index_dir / "qdrant"))
        self._bm25: BM25Okapi | None = None
        self._bm25_chunks: list[Chunk] = []
        self._ensure_collection()
        self.refresh_bm25()

    # ---------- setup ----------
    def _ensure_collection(self):
        if self.qdrant.collection_exists(COLLECTION):
            return
        dim = len(next(iter(get_embedder(self.embed_model).embed(["dimension probe"]))))
        self.qdrant.create_collection(
            COLLECTION, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
        )
        self.qdrant.create_payload_index(COLLECTION, "groups", models.PayloadSchemaType.KEYWORD)
        self.qdrant.create_payload_index(COLLECTION, "doc_id", models.PayloadSchemaType.KEYWORD)

    # ---------- metadata ----------
    def fingerprint(self, doc_id: str) -> str | None:
        row = self.db.execute("SELECT fingerprint FROM docs WHERE doc_id=?", (doc_id,)).fetchone()
        return row[0] if row else None

    def doc_ids(self) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT doc_id FROM docs")}

    def all_chunks(self) -> list[Chunk]:
        rows = self.db.execute(
            "SELECT chunk_id, doc_id, title, section, page, text, groups FROM chunks ORDER BY doc_id, ord"
        ).fetchall()
        return [Chunk(r[0], r[1], r[2], r[3], r[4], r[5], json.loads(r[6])) for r in rows]

    def stats(self) -> dict:
        d = self.db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        c = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"docs": d, "chunks": c}

    # ---------- writes (incremental) ----------
    def delete_doc(self, doc_id: str):
        with self._lock:
            self.qdrant.delete(
                COLLECTION,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
                    )
                ),
            )
            self.db.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self.db.execute("DELETE FROM docs WHERE doc_id=?", (doc_id,))
            self.db.commit()

    def replace_doc(self, doc_id: str, title: str, fingerprint: str, groups: list[str], chunks: list[Chunk]):
        with self._lock:
            self.delete_doc(doc_id)
            if chunks:
                vectors = list(get_embedder(self.embed_model).embed([c.text for c in chunks]))
                self.qdrant.upsert(
                    COLLECTION,
                    points=[
                        models.PointStruct(
                            id=_point_id(c.chunk_id),
                            vector=v.tolist(),
                            payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id, "groups": c.groups},
                        )
                        for c, v in zip(chunks, vectors)
                    ],
                )
            self.db.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                [
                    (c.chunk_id, c.doc_id, i, c.title, c.section, c.page, c.text, json.dumps(c.groups))
                    for i, c in enumerate(chunks)
                ],
            )
            self.db.execute(
                "INSERT INTO docs VALUES (?,?,?,?,?)", (doc_id, title, fingerprint, json.dumps(groups), len(chunks))
            )
            self.db.commit()

    def refresh_bm25(self):
        with self._lock:
            chunks = self.all_chunks()
            self._bm25_chunks = chunks
            self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None
            self._by_id = {c.chunk_id: c for c in chunks}

    # ---------- reads (ACL enforced here) ----------
    def dense_search(self, query: str, user_groups: set[str], limit: int) -> list[tuple[Chunk, float]]:
        qvec = next(iter(get_embedder(self.embed_model).query_embed(query)))
        res = self.qdrant.query_points(
            COLLECTION,
            query=qvec.tolist(),
            query_filter=models.Filter(
                must=[models.FieldCondition(key="groups", match=models.MatchAny(any=sorted(user_groups)))]
            ),
            limit=limit,
            with_payload=True,
        )
        out = []
        for p in res.points:
            c = self._by_id.get(p.payload["chunk_id"])
            if c is not None:
                out.append((c, float(p.score)))
        return out

    def bm25_search(self, query: str, user_groups: set[str], limit: int) -> list[tuple[Chunk, float]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        allowed = np.array([c.readable_by(user_groups) for c in self._bm25_chunks])
        scores = np.where(allowed, scores, -np.inf)
        order = np.argsort(-scores)[:limit]
        return [(self._bm25_chunks[i], float(scores[i])) for i in order if np.isfinite(scores[i]) and scores[i] > 0]

    def close(self):
        self.qdrant.close()
        self.db.close()
