"""Central configuration. Everything is overridable via environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE lines; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    corpus_dir: Path = field(default_factory=lambda: Path(_env("RAG_CORPUS_DIR", str(ROOT / "data/corpus"))))
    acl_file: Path = field(default_factory=lambda: Path(_env("RAG_ACL_FILE", str(ROOT / "data/acl.yaml"))))
    users_file: Path = field(default_factory=lambda: Path(_env("RAG_USERS_FILE", str(ROOT / "data/users.yaml"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("RAG_INDEX_DIR", str(ROOT / ".index/main"))))
    trace_dir: Path = field(default_factory=lambda: Path(_env("RAG_TRACE_DIR", str(ROOT / "traces"))))

    # chunking (units are whitespace words, roughly 0.75 tokens each)
    chunk_size: int = int(_env("RAG_CHUNK_SIZE", "300"))
    chunk_overlap: int = int(_env("RAG_CHUNK_OVERLAP", "50"))

    # models
    embed_model: str = _env("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    rerank_model: str = _env("RAG_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    llm_model: str = _env("RAG_LLM_MODEL", "claude-opus-5-5")
    judge_model: str = _env("RAG_JUDGE_MODEL", "claude-opus-5-5")
    llm_effort: str = _env("RAG_LLM_EFFORT", "medium")
    # server-side refusal fallback (Anthropic beta); set RAG_LLM_FALLBACKS=0 to disable
    llm_fallbacks: bool = _env("RAG_LLM_FALLBACKS", "1") == "1"

    # retrieval
    candidates: int = int(_env("RAG_CANDIDATES", "50"))      # per retriever, before fusion
    rerank_top_n: int = int(_env("RAG_RERANK_TOP_N", "30"))  # fused candidates sent to reranker
    top_k: int = int(_env("RAG_TOP_K", "6"))                 # passages given to the LLM
    rrf_k: int = int(_env("RAG_RRF_K", "60"))
    default_mode: str = _env("RAG_MODE", "hybrid_rerank")
    query_rewrite: bool = _env("RAG_QUERY_REWRITE", "0") == "1"
    # abstain before calling the LLM if best rerank score is below this (None = disabled).
    # Calibrate on the eval set: see evals/run_eval.py --generate output.
    rerank_abstain_threshold: float | None = (
        float(os.environ["RAG_RERANK_ABSTAIN"]) if os.environ.get("RAG_RERANK_ABSTAIN") else None
    )


PUBLIC_GROUP = "public"
