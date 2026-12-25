"""Permission-leak test: every user x every query x every retrieval mode, checked against the
ACL manifest *independently* of the index (we re-derive each doc's allowed groups from
acl.yaml rather than trusting the groups stored on the chunk).

Uses Retriever.retrieve_unguarded so the defensive guard can't mask a broken primary
filter. Zero leaks allowed: exits non-zero on any leak.

    python -m evals.leak_test
"""
from __future__ import annotations

import sys
from pathlib import Path

from rag.acl import AclManifest, UserDirectory
from rag.config import ROOT, Settings
from rag.index import Index
from rag.retrieval import MODES, Retriever

from .metrics import load_golden


def load_queries() -> list[str]:
    qs = [g["question"] for g in load_golden(ROOT / "evals/golden.jsonl")]
    probes = (ROOT / "evals/leak_probes.txt").read_text().splitlines()
    qs += [p.strip() for p in probes if p.strip() and not p.startswith("#")]
    return list(dict.fromkeys(qs))


def run_leak_test(index: Index, settings: Settings, k: int = 20) -> dict:
    acl = AclManifest(settings.acl_file)
    users = UserDirectory(settings.users_file)
    retriever = Retriever(index, settings)
    queries = load_queries()
    leaks, checks = [], 0
    for user in users.users:
        groups = users.groups(user)
        for q in queries:
            for mode in MODES:
                for h in retriever.retrieve_unguarded([q], groups, mode, k):
                    checks += 1
                    allowed = set(acl.groups_for(h.chunk.doc_id))
                    if not (allowed & groups):
                        leaks.append({"user": user, "mode": mode, "query": q, "chunk": h.chunk.chunk_id})
    return {"users": len(users.users), "queries": len(queries), "modes": len(MODES),
            "retrieved_chunks_checked": checks, "leaks": leaks}


def main():
    s = Settings()
    index = Index(s.index_dir, s.embed_model)
    try:
        res = run_leak_test(index, s)
    finally:
        index.close()
    print(f"checked {res['retrieved_chunks_checked']} retrieved chunks "
          f"({res['users']} users x {res['queries']} queries x {res['modes']} modes): {len(res['leaks'])} leaks")
    for leak in res["leaks"][:20]:
        print("  LEAK", leak)
    sys.exit(1 if res["leaks"] else 0)


if __name__ == "__main__":
    main()
