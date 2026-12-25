"""Incremental ingestion: only new/changed docs (content, ACL, or chunk params) are re-indexed;
docs removed from the corpus are deleted from every index.

    python -m rag.ingest                 # uses RAG_* settings
    python -m rag.ingest --chunk-size 500 --index-dir .index/cs500
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

from .acl import AclManifest
from .chunker import chunk_sections
from .config import Settings
from .index import Index
from .parsers import SUPPORTED, doc_title, parse_file

log = logging.getLogger(__name__)


def ingest(index: Index, corpus_dir: Path, acl: AclManifest, chunk_size: int, overlap: int) -> dict:
    t0 = time.time()
    report = {"added": [], "updated": [], "unchanged": 0, "deleted": [], "failed": []}
    seen: set[str] = set()
    existing = index.doc_ids()
    for path in sorted(p for p in corpus_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED):
        doc_id = path.relative_to(corpus_dir).as_posix()
        seen.add(doc_id)
        groups = acl.groups_for(doc_id)
        h = hashlib.sha256(path.read_bytes())
        h.update(json.dumps([groups, chunk_size, overlap]).encode())
        fp = h.hexdigest()
        if index.fingerprint(doc_id) == fp:
            report["unchanged"] += 1
            continue
        try:
            sections = parse_file(path)
            title = doc_title(path, sections)
            chunks = chunk_sections(doc_id, title, sections, groups, chunk_size, overlap)
            index.replace_doc(doc_id, title, fp, groups, chunks)
            report["updated" if doc_id in existing else "added"].append(doc_id)
        except Exception as e:  # keep going; one bad file shouldn't block the corpus
            log.exception("failed to ingest %s", doc_id)
            report["failed"].append({"doc_id": doc_id, "error": str(e)})
    for doc_id in existing - seen:
        index.delete_doc(doc_id)
        report["deleted"].append(doc_id)
    index.refresh_bm25()
    report["stats"] = index.stats()
    report["seconds"] = round(time.time() - t0, 2)
    return report


def main():
    logging.basicConfig(level=logging.INFO)
    s = Settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=s.corpus_dir)
    ap.add_argument("--index-dir", type=Path, default=s.index_dir)
    ap.add_argument("--chunk-size", type=int, default=s.chunk_size)
    ap.add_argument("--overlap", type=int, default=s.chunk_overlap)
    a = ap.parse_args()
    idx = Index(a.index_dir, s.embed_model)
    try:
        print(json.dumps(ingest(idx, a.corpus, AclManifest(s.acl_file), a.chunk_size, a.overlap), indent=2))
    finally:
        idx.close()


if __name__ == "__main__":
    main()
