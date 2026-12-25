"""Offline tests (no LLM calls). The embedding/reranker models download on first run."""
from pathlib import Path

import pytest

from evals.leak_test import run_leak_test
from evals.metrics import recall_at_k
from rag.acl import AclManifest
from rag.chunker import chunk_sections
from rag.config import Settings
from rag.index import Index
from rag.ingest import ingest
from rag.models import Section
from rag.parsers import parse_html
from rag.retrieval import Retriever


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    s = Settings()
    s.index_dir = tmp_path_factory.mktemp("idx")
    s.trace_dir = None
    idx = Index(s.index_dir, s.embed_model)
    ingest(idx, s.corpus_dir, AclManifest(s.acl_file), 300, 50)
    yield s, idx
    idx.close()


def test_chunker_respects_sections_and_overlap():
    words = " ".join(f"w{i}" for i in range(250))
    chunks = chunk_sections("d.md", "T", [Section("A", words), Section("B", "short")], ["g"], 100, 20)
    assert [c.section for c in chunks] == ["A", "A", "A", "B"]
    assert chunks[1].text.split("\n", 1)[1].split()[0] == "w80"


def test_html_tables_flattened():
    secs = parse_html("<h2>X</h2><table><tr><td>a</td><td>b</td></tr></table>")
    assert secs[0].heading == "X" and "a | b" in secs[0].text


def test_zero_permission_leaks(env):
    s, idx = env
    res = run_leak_test(idx, s, k=20)
    assert res["retrieved_chunks_checked"] > 0
    assert res["leaks"] == []


def test_restricted_doc_invisible_but_visible_to_owner(env):
    s, idx = env
    r = Retriever(idx, s)
    q = ["Senior Software Engineer salary range"]
    assert not any(h.chunk.doc_id.startswith("hr/") for h in r.retrieve(q, {"public", "employees", "engineering"}, "hybrid", 20))
    assert any(h.chunk.doc_id.startswith("hr/") for h in r.retrieve(q, {"public", "employees", "hr"}, "hybrid", 3))


def test_incremental_reindex(env, tmp_path):
    s, idx = env
    rep = ingest(idx, s.corpus_dir, AclManifest(s.acl_file), 300, 50)
    assert rep["added"] == rep["updated"] == rep["deleted"] == [] and rep["unchanged"] > 0


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "hybrid_rerank"])
def test_retrieval_finds_obvious_answer(env, mode):
    s, idx = env
    hits = Retriever(idx, s).retrieve(["hotel limit per night London"], {"public", "employees"}, mode, 5)
    labels = [{"doc": "policies/travel_and_expenses.md", "quote": "$250 in tier-1 cities"}]
    assert recall_at_k([h.chunk for h in hits], labels, 5) == 1.0
