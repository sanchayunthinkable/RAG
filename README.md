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

---

## 1. Prerequisites

| Requirement | Notes |
|---|---|
| Python **3.10+** (tested on 3.12) | `python3 --version` |
| `git` | to clone the repo |
| Internet on first run | the embedding (~70 MB) and reranker (~90 MB) models download once to the fastembed cache |
| Anthropic API key | only needed for answering questions (`/ask`) and the generation eval. Search, tests, the retrieval ablation and the leak test run without it. |
| *(optional)* `tesseract` | only for OCR on scanned PDFs: `sudo apt install tesseract-ocr` then `pip install pytesseract pillow` |

No Docker, Postgres or GPU is needed. Qdrant runs embedded, inside the Python process.

---

## 2. Installation

```bash
# 1. clone
git clone https://github.com/sanchayunthinkable/RAG.git
cd RAG

# 2. create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 3. install all required modules
pip install --upgrade pip
pip install -r requirements.txt

# 4. configure
cp .env.example .env                 # Windows: copy .env.example .env
#    open .env and set ANTHROPIC_API_KEY=sk-ant-...
```

<details>
<summary>Faster alternative with <code>uv</code></summary>

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt
```
</details>

Check the install:

```bash
python -c "import anthropic, fastapi, qdrant_client, fastembed, rank_bm25, streamlit; print('ok')"
```

---

## 3. How to run

Run every command from the repo root with the virtual environment activated.

### Step 1: build the index

```bash
python -m rag.ingest
```

This parses `data/corpus/`, chunks it, tags each chunk with its permissions from `data/acl.yaml`, and builds the vector and keyword indexes in `.index/main/`. It's incremental: re-running only processes new, changed or deleted files. The first run also downloads the embedding model.

Expected output ends with something like `"stats": {"docs": 7, "chunks": 25}`.

### Step 2: run the tests (no API key needed)

```bash
pytest
```

Runs 9 offline tests, including the **zero permission-leak test**. The first run takes a few minutes while models download.

### Step 3: start the API

```bash
uvicorn rag.api:app --port 8000
```

- Interactive API docs: http://localhost:8000/docs
- If the index is empty, the API ingests the corpus on startup.

Try it from another terminal. The `X-User` header picks a demo user from `data/users.yaml` (`guest`, `alice`, `bob`, `carol`, `dana`, `admin`):

```bash
# health
curl localhost:8000/health

# retrieval only (no LLM call)
curl -s localhost:8000/search -H 'X-User: alice' -H 'content-type: application/json' \
     -d '{"query": "hotel limit in London", "k": 3}'

# full answer with citations (needs ANTHROPIC_API_KEY)
curl -s localhost:8000/ask -H 'X-User: alice' -H 'content-type: application/json' \
     -d '{"question": "What is the hotel limit per night in London?"}'

# permission check: alice (engineering) asking an HR-only question should abstain
curl -s localhost:8000/ask -H 'X-User: alice' -H 'content-type: application/json' \
     -d '{"question": "What is the salary range for a Senior Software Engineer?"}'

# re-index after changing documents (admin only)
curl -s -X POST localhost:8000/admin/reindex -H 'X-User: admin'
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | status and index size |
| `POST /ask` | answer with citations, or an abstention. Body: `question`, optional `mode`, `rewrite` |
| `POST /search` | retrieved passages only. Body: `query`, optional `mode`, `k` |
| `POST /feedback` | thumbs up/down on an answer (`trace_id`, `question`, `rating`) |
| `POST /admin/reindex` | incremental re-index (users in the `admin` group) |

`mode` is one of `dense`, `bm25`, `hybrid`, `hybrid_rerank` (default).

### Step 4: start the UI

Keep the API running, and in a second terminal (venv activated):

```bash
streamlit run ui/app.py
```

Open http://localhost:8501, pick a user and retrieval mode in the sidebar, and ask a question.
If the API runs somewhere else, set `RAG_API_URL`.

### Step 5: run the evals

**Stop the API first.** Embedded Qdrant allows only one process per index directory.

```bash
# retrieval ablation (modes x chunk sizes) + leak test: free, local
python -m evals.run_eval

# also evaluate generation (correctness, faithfulness, citations, abstention): calls Claude
python -m evals.run_eval --generate

# leak test on its own (exits non-zero on any leak)
python -m evals.leak_test

# turn thumbs-down feedback into draft eval cases for labeling
python -m evals.feedback_to_cases
```

Reports are written to `evals/reports/report-<timestamp>.md` (+ `.json`). Useful flags:
`--chunk-sizes 150,300,600`, `--modes hybrid,hybrid_rerank`, `--gen-mode hybrid_rerank`, `--gen-chunk-size 300`.

---

## 4. Using your own documents

1. Put files in `data/corpus/` (`.pdf`, `.docx`, `.html`, `.md`, `.txt`; subfolders are fine).
2. Map folders to groups in `data/acl.yaml` (first matching glob wins), and users to groups in `data/users.yaml`.
3. Run `python -m rag.ingest` (or `POST /admin/reindex` while the API is running).
4. Write 60–100 labeled questions in `evals/golden.jsonl`. Each line looks like:
   ```json
   {"id": "q01", "user": "alice", "question": "...", "answerable": true,
    "reference_answer": "...", "relevant": [{"doc": "policies/travel.md", "quote": "short exact quote"}]}
   ```
   Use `"answerable": false` with `"relevant": []` for questions that should be refused (not in the corpus, or forbidden for that user).

---

## 5. Configuration

All settings are in `rag/config.py`, overridable via `.env` or environment variables (see [.env.example](.env.example) for the full list). Common ones:

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | – | Claude API key (or use `ant auth login`) |
| `RAG_MODE` | `hybrid_rerank` | default retrieval mode |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `300` / `50` | chunking, in words (re-ingest after changing) |
| `RAG_TOP_K` | `6` | passages given to the LLM |
| `RAG_QUERY_REWRITE` | `0` | `1` = LLM rewrites/splits the question into sub-queries |
| `RAG_RERANK_ABSTAIN` | unset | abstain without calling the LLM if the top rerank score is below this |
| `RAG_LLM_MODEL` | `claude-opus-5-5` | answering model |
| `RAG_LLM_FALLBACKS` | `1` | Anthropic server-side refusal fallback (beta); `0` disables it |

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `Storage folder ... is already accessed by another instance of Qdrant client` | Another process (usually the API) has the index open. Stop it, or point evals at a different `RAG_INDEX_DIR`. |
| `401 Unknown user` | The `X-User` header must be a user listed in `data/users.yaml`. |
| `anthropic.AuthenticationError` / "Could not resolve authentication method" | Set `ANTHROPIC_API_KEY` in `.env` or run `ant auth login`. |
| First `ingest` / `pytest` is slow | One-time model download; later runs are fast. |
| `ModuleNotFoundError: rag` | Run commands from the repo root with the venv activated. |
| Changed `acl.yaml` or chunk size but results look stale | Re-run `python -m rag.ingest`; both are part of each document's fingerprint, so affected docs are re-indexed. |
| A scanned PDF yields no text | Install `tesseract-ocr`, `pytesseract` and `pillow`, then re-ingest. |

---

## 7. Project layout

```
rag/            core package
  config.py       settings (.env / env vars)
  parsers.py      PDF/DOCX/HTML/MD -> sections (tables, OCR)
  chunker.py      section-aware chunking
  acl.py          doc->groups and user->groups
  index.py        Qdrant + BM25 + SQLite; ACL-filtered search
  ingest.py       incremental ingestion (python -m rag.ingest)
  retrieval.py    dense / bm25 / hybrid / hybrid_rerank + ACL guard
  generation.py   grounded prompt, citations, abstention, query rewrite
  llm.py          Anthropic SDK wrapper
  assistant.py    end-to-end query path with tracing
  tracing.py      JSONL traces
  api.py          FastAPI app
evals/          golden set, metrics, run_eval, leak_test, feedback_to_cases
data/           corpus/ (sample docs), acl.yaml, users.yaml
ui/app.py       Streamlit UI
tests/          offline pytest suite
docs/GUIDE.md   step-by-step walkthrough with architecture diagrams
```
