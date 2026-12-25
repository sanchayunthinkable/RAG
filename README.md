# RAG Knowledge Assistant with Permissions and Evals

A question-answering assistant over real documents, with:

- **hybrid retrieval**: dense (Qdrant, bge-small) + BM25, fused with RRF
- **cross-encoder reranking**
- **citations** validated against the passages the model was actually shown
- **abstention** when the answer isn't in the user's documents
- **per-user access control enforced at retrieval time**, with a zero-leak test
- **incremental re-indexing**, **per-stage tracing**, and **feedback → eval cases**
- **a measured eval report**: recall@k, MRR, faithfulness, correctness, citation accuracy, ablations

Stack: Python, FastAPI, Qdrant (embedded), rank-bm25, fastembed (ONNX embeddings + reranker, no GPU or torch needed), Claude (`claude-opus-5-5`), Streamlit.

**New here? Read [docs/GUIDE.md](docs/GUIDE.md).** It covers the architecture diagrams, request lifecycle, permission model, and a file-by-file reading order.

## Quickstart

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env                               # then set ANTHROPIC_API_KEY (or `ant auth login`)

.venv/bin/python -m rag.ingest                     # build the index (incremental)
.venv/bin/python -m pytest                         # offline tests incl. zero-leak test
.venv/bin/python -m evals.run_eval                 # retrieval ablation + leak test (free)
.venv/bin/python -m evals.run_eval --generate      # + generation eval (calls Claude)

.venv/bin/uvicorn rag.api:app --port 8000
.venv/bin/streamlit run ui/app.py
```

## Layout

```
rag/        ingestion, index, retrieval, generation, tracing, API
evals/      golden set, metrics, ablation runner, leak test, feedback→cases
data/       corpus/ (sample docs), acl.yaml (doc→groups), users.yaml (user→groups)
ui/         Streamlit front end
docs/       GUIDE.md: step-by-step walkthrough with diagrams
```

## Configuration

All settings live in `rag/config.py` and can be overridden with environment variables, for example:
`RAG_CHUNK_SIZE`, `RAG_MODE`, `RAG_TOP_K`, `RAG_QUERY_REWRITE=1`, `RAG_RERANK_ABSTAIN=-3`,
`RAG_LLM_MODEL`, `RAG_LLM_EFFORT`, `RAG_LLM_FALLBACKS=0`.

Generation uses Anthropic's server-side refusal fallback (beta `server-side-fallback-2026-07-01`,
`fallbacks="default"`). Set `RAG_LLM_FALLBACKS=0` to turn it off.

## Data

`data/corpus/` holds a small fictional sample corpus with mixed permissions so everything
runs out of the box. For the real project, replace it with public documents and grow
`evals/golden.jsonl` to 60–100 labeled questions (see the format notes in `evals/metrics.py`).
