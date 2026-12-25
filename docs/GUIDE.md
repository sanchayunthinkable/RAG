# Understanding the Project — a Step-by-Step Guide

This guide walks through the RAG Knowledge Assistant in the order a request actually flows,
so you can read the code top to bottom and know why each piece exists.

---

## 1. What the system does, in one paragraph

A user asks a question. The system finds the most relevant passages **among only the
documents that user is allowed to read**, asks Claude to answer **using only those
passages**, checks that the answer cites real passages, and otherwise **abstains**
("I couldn't find this"). Every stage is traced, and a separate eval harness measures
retrieval quality, answer quality, and permission leaks.

---

## 2. Architecture at a glance

```mermaid
flowchart TB
    subgraph S["① Sources"]
        S1[PDF / DOCX]
        S2[HTML / Wiki]
        S3[Markdown / TXT]
    end

    subgraph I["② Ingestion — rag/ingest.py"]
        P["Parser + OCR + tables<br/>rag/parsers.py"]
        A["ACL tagging<br/>rag/acl.py + data/acl.yaml"]
        C["Section-aware chunker<br/>rag/chunker.py"]
        E["Embedder (bge-small, ONNX)"]
    end

    subgraph X["③ Index — rag/index.py"]
        V[("Qdrant vectors<br/>+ groups payload")]
        B[("BM25 keyword index")]
        M[("SQLite: docs, chunks,<br/>ACL, fingerprints")]
    end

    subgraph Q["④ Query path — rag/retrieval.py"]
        RW["Query rewrite (optional)<br/>rag/generation.py"]
        H["Dense + BM25<br/>ACL filter inside each search"]
        F["Reciprocal Rank Fusion"]
        R["Cross-encoder reranker"]
        G2["ACL guard (2nd check)"]
    end

    subgraph G["⑤ Generation — rag/generation.py"]
        CB["Context builder (S1..Sk)"]
        L["Claude, grounded prompt,<br/>JSON schema output"]
        CK["Citation validation<br/>+ abstain decision"]
    end

    subgraph QL["⑥ Quality loop — evals/ + rag/tracing.py"]
        T["Per-stage traces (JSONL)"]
        EV["Golden set → recall@k, MRR,<br/>faithfulness, correctness, citations"]
        LK["Permission-leak test (0 allowed)"]
        FB["User feedback → candidate eval cases"]
    end

    S --> P --> A --> C --> E
    E --> V
    C --> B
    C --> M
    U((User + X-User)) --> API["FastAPI — rag/api.py"] --> RW --> H
    V --> H
    B --> H
    H --> F --> R --> G2 --> CB --> L --> CK --> API
    API --> T
    API -. 👍/👎 .-> FB --> EV
    T --> EV
```

---

## 3. Request lifecycle (sequence)

```mermaid
sequenceDiagram
    autonumber
    actor U as User (UI)
    participant API as FastAPI /ask
    participant Dir as UserDirectory
    participant Ret as Retriever
    participant Qd as Qdrant (dense)
    participant BM as BM25
    participant RR as Reranker
    participant LLM as Claude
    participant Tr as Tracer

    U->>API: POST /ask {question} + X-User: alice
    API->>Dir: groups("alice")
    Dir-->>API: {public, employees, engineering}
    API->>Ret: retrieve(question, groups, mode)
    par ACL-filtered searches
        Ret->>Qd: vector search WHERE groups ∈ user_groups
        Ret->>BM: BM25 scores, unreadable chunks masked to -inf
    end
    Ret->>Ret: RRF fusion → top 30
    Ret->>RR: rerank(question, 30 passages)
    RR-->>Ret: scores → top 6
    Ret->>Ret: guard(): drop + log anything unreadable
    API->>LLM: system rules + <passages S1..S6> + question (JSON schema)
    LLM-->>API: {answerable, answer, citations:[S2,S4]}
    API->>API: keep only citations that exist; abstain if none / unanswerable
    API->>Tr: write trace (spans, timings, hits, tokens)
    API-->>U: answer + citations + trace_id
```

---

## 4. Walk through the code in this order

| Step | Read | What to look for |
|---|---|---|
| 1 | [`rag/config.py`](../rag/config.py) | Every knob (chunk size, models, k values, modes) is an env var. |
| 2 | [`rag/models.py`](../rag/models.py) | `Section` → `Chunk` → `Hit`. A `Chunk` carries its `groups` (ACL). |
| 3 | [`data/acl.yaml`](../data/acl.yaml), [`data/users.yaml`](../data/users.yaml), [`rag/acl.py`](../rag/acl.py) | Docs → groups (first-match glob rules); users → groups. Everyone gets `public`. |
| 4 | [`rag/parsers.py`](../rag/parsers.py) | One parser per file type, all returning `Section(heading, text, page)`. Tables become `a \| b \| c` rows; scanned PDF pages fall back to OCR. |
| 5 | [`rag/chunker.py`](../rag/chunker.py) | Sliding window within a section; each chunk starts with `Title > Section` so search sees context. |
| 6 | [`rag/index.py`](../rag/index.py) | Three stores. **`dense_search` and `bm25_search` take `user_groups` and filter inside the search**, so this is where permissions are enforced. |
| 7 | [`rag/ingest.py`](../rag/ingest.py) | Fingerprint = hash(file bytes + ACL + chunk params). Unchanged docs are skipped, changed ones replaced, and removed ones deleted. That gives incremental re-indexing. |
| 8 | [`rag/retrieval.py`](../rag/retrieval.py) | The four modes (`dense`, `bm25`, `hybrid`, `hybrid_rerank`), RRF, the reranker, and the defensive `guard()`. |
| 9 | [`rag/llm.py`](../rag/llm.py), [`rag/generation.py`](../rag/generation.py) | Grounded system prompt, JSON-schema output, citation validation, and the four abstain reasons. |
| 10 | [`rag/assistant.py`](../rag/assistant.py), [`rag/tracing.py`](../rag/tracing.py) | Glue for the whole query path. Each stage is a timed span with one JSONL line per request. |
| 11 | [`rag/api.py`](../rag/api.py), [`ui/app.py`](../ui/app.py) | `/ask`, `/search`, `/feedback`, `/admin/reindex`, `/health`, plus a Streamlit front end. |
| 12 | [`evals/`](../evals) | `metrics.py` → `run_eval.py` → `leak_test.py` → `feedback_to_cases.py`. |

---

## 5. The permission model (the part that must never break)

```mermaid
flowchart LR
    D[doc path<br/>hr/comp.md] -->|acl.yaml rule| G[groups: hr]
    G -->|stamped on every chunk| CH[(chunk.groups)]
    UQ[user bob] -->|users.yaml| UG["{public, employees, hr}"]
    CH --> F{groups ∩ user_groups ≠ ∅ ?}
    UG --> F
    F -- yes --> OK[candidate for ranking]
    F -- no --> NO[never scored, never reranked,<br/>never sent to the LLM]
```

Design rules:

1. **Filter before ranking, not after generation.** Restricted text must never reach the reranker or the LLM, because a prompt can leak what it sees.
2. **Two independent checks.** The primary filter sits in the search calls, and `guard()` re-checks the results. If the guard ever drops something, that's a bug, and it's logged as `ACL VIOLATION`.
3. **The leak test doesn't trust the index.** It re-derives each doc's allowed groups from `acl.yaml` and calls `retrieve_unguarded`, so the guard can't hide a bug.
4. **ACL changes trigger re-indexing.** The ACL is part of the doc fingerprint.

---

## 6. Abstention: when the assistant says "I don't know"

| Reason | Where it triggers |
|---|---|
| `no_passages` | Nothing readable was retrieved, for example a guest asking about an employee-only policy. |
| `low_retrieval_score` | Best rerank score is below `RAG_RERANK_ABSTAIN` (off by default; tune it on the eval). |
| `model_abstained` | Claude set `answerable: false` because the passages don't contain the answer. |
| `no_valid_citations` | Claude answered but cited no passage that actually exists, so the answer is dropped. |
| `refusal: …` | The model and its server-side fallback both declined. |

---

## 7. How evaluation works

```mermaid
flowchart LR
    GS[evals/golden.jsonl<br/>question, user, answerable,<br/>reference_answer, relevant: doc+quote] --> AB
    subgraph AB[Retrieval ablation, free]
        direction TB
        CS[chunk sizes 150/300/600] --> MO[modes: dense, bm25,<br/>hybrid, hybrid_rerank]
        MO --> RM[recall@1/3/5/10, MRR, p50 latency]
    end
    AB --> BEST[best config by MRR]
    BEST --> GEN[Generation eval, calls Claude<br/>correctness, faithfulness,<br/>citation precision, abstain rates]
    GS --> LT[Leak test: users × queries × modes]
    RM & GEN & LT --> REP[evals/reports/report-*.md]
```

- **Labels are `(doc, quote)`, not chunk ids.** The same golden set then stays valid when chunk size changes, which is what makes the chunk-size ablation possible.
- **Unanswerable and forbidden questions are first-class.** They measure abstention, and they double as end-to-end permission checks (for example, alice asking for HR salary bands).
- **The LLM judge** scores *faithful* (supported by the passages) and *correct* (matches the reference) separately. Faithful-but-wrong points at retrieval; unfaithful points at generation.

---

## 8. Running it yourself, step by step

```bash
# 0. setup
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env                  # set ANTHROPIC_API_KEY there (or: ant auth login)

# 1. ingest the corpus (incremental, so it's safe to re-run)
.venv/bin/python -m rag.ingest

# 2. offline tests, including the zero-leak test (no API key needed)
.venv/bin/python -m pytest

# 3. retrieval ablation + leak test (free, local)
.venv/bin/python -m evals.run_eval

# 4. full eval including generation (calls Claude)
.venv/bin/python -m evals.run_eval --generate

# 5. serve
.venv/bin/uvicorn rag.api:app --port 8000
.venv/bin/streamlit run ui/app.py

# 6. try it from the shell
curl -s localhost:8000/ask -H 'X-User: alice' -H 'content-type: application/json' \
     -d '{"question":"What is the hotel limit in London?"}' | jq .answer
```

Qdrant local mode allows only one process per index directory, so stop the API before running evals against `.index/main`. The ablation uses its own `.index/ablation_cs*` directories.

---

## 9. Mapping to the 4-week milestones

| Week | Deliverable | Status in this repo |
|---|---|---|
| 1 | Ingestion, dense baseline, eval set | Done: parsers, chunker, Qdrant, `dense` mode, golden format plus 18 seed questions. **Grow it to 60–100 on your real corpus.** |
| 2 | Hybrid, rerank, citations, ablations | Done: BM25, RRF, cross-encoder, validated citations, `run_eval` ablation table. |
| 3 | ACL, abstention, tracing, incremental re-index | Done: ACL at retrieval plus a guard, 5 abstain paths, JSONL traces, fingerprint re-indexing, leak test. |
| 4 | UI, write-up with numbers | Streamlit UI is done. **Write-up: run `--generate` on your real corpus and paste the report tables.** |
| Stretch | Routing, multi-hop, table/image-aware retrieval | Starting points: query rewrite/decomposition already fuses sub-queries; per-index routing would choose an `Index` per query. |

---

## 10. Where to go next

- Swap the sample corpus in `data/corpus/` for real public docs (cloud provider docs, open-source docs, government policies), and update `data/acl.yaml`.
- Grow `evals/golden.jsonl` to 60–100 questions. Include multi-passage, numeric, table, unanswerable, and forbidden cases.
- Move to server Qdrant or pgvector for multi-process deployments (payload indexes only take effect on server Qdrant).
- Replace the `X-User` header with real auth (OIDC/JWT group claims).
- Export traces to Langfuse or Phoenix by replacing `Trace.finish()` with an OpenTelemetry exporter.
