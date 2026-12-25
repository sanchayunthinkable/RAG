"""Eval runner: retrieval ablations, optional generation eval, and the leak test.
Writes evals/reports/report-<timestamp>.md (+ .json with per-question detail).

    # retrieval only (free, local): ablation over modes x chunk sizes + leak test
    python -m evals.run_eval

    # also run generation on the best config (calls Claude: costs money)
    python -m evals.run_eval --generate

Stop the API first: Qdrant local mode allows one process per index directory.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from rag.acl import AclManifest, UserDirectory
from rag.assistant import Assistant
from rag.config import ROOT, Settings
from rag.generation import build_context
from rag.index import Index
from rag.ingest import ingest
from rag.llm import structured_call
from rag.retrieval import MODES, Retriever

from .leak_test import run_leak_test
from .metrics import is_relevant, load_golden, mean, recall_at_k, reciprocal_rank

KS = (1, 3, 5, 10)


# ---------------- retrieval ----------------
def eval_retrieval(retriever: Retriever, users: UserDirectory, golden: list[dict], mode: str) -> dict:
    rows, latencies = [], []
    for g in golden:
        if not g["answerable"]:
            continue
        t = time.perf_counter()
        hits = retriever.retrieve_unguarded([g["question"]], users.groups(g["user"]), mode, max(KS))
        latencies.append((time.perf_counter() - t) * 1000)
        chunks = [h.chunk for h in hits]
        row = {"id": g["id"], "rr": reciprocal_rank(chunks, g["relevant"]),
               "top": [c.chunk_id for c in chunks[:5]]}
        for k in KS:
            row[f"r@{k}"] = recall_at_k(chunks, g["relevant"], k)
        rows.append(row)
    summary = {f"recall@{k}": mean(r[f"r@{k}"] for r in rows) for k in KS}
    summary["mrr"] = mean(r["rr"] for r in rows)
    summary["p50_ms"] = sorted(latencies)[len(latencies) // 2] if latencies else float("nan")
    return {"summary": summary, "rows": rows}


# ---------------- generation ----------------
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "faithful": {"type": "boolean"},
        "correct": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["faithful", "correct", "reason"],
    "additionalProperties": False,
}

JUDGE_SYSTEM = """You grade answers from a retrieval-augmented assistant.
- faithful: true if every factual claim in the ANSWER is supported by the PASSAGES (ignore citation markers). An answer that declines to answer is faithful.
- correct: true if the ANSWER conveys the same key facts as the REFERENCE ANSWER, with no contradictions. Extra correct detail is fine; missing a key fact is not.
Be strict and give a one-sentence reason."""


def judge(settings: Settings, question: str, answer: str, reference: str, passages: str) -> dict:
    user = (f"<passages>\n{passages}\n</passages>\n\nQUESTION: {question}\n\n"
            f"REFERENCE ANSWER: {reference}\n\nANSWER: {answer}")
    data, _ = structured_call(settings, system=JUDGE_SYSTEM, user=user, schema=JUDGE_SCHEMA,
                              model=settings.judge_model, max_tokens=4000)
    return data


def eval_generation(assistant: Assistant, users: UserDirectory, golden: list[dict], mode: str) -> dict:
    s = assistant.s
    rows = []
    for g in golden:
        res = assistant.ask(g["question"], g["user"], users.groups(g["user"]), mode=mode)
        row = {"id": g["id"], "answerable": g["answerable"], "abstained": res["abstained"],
               "reason": res["abstain_reason"], "answer": res["answer"], "trace_id": res["trace_id"],
               "citations": [c["chunk_id"] for c in res["citations"]], "invalid_citations": res["invalid_citations"]}
        if g["answerable"] and not res["abstained"]:
            # citation accuracy: share of cited passages that are labeled relevant
            cited = [h for h in assistant.index.all_chunks() if h.chunk_id in row["citations"]]
            row["citation_precision"] = mean(1.0 if is_relevant(c, g["relevant"]) else 0.0 for c in cited)
            row["citation_hit"] = any(is_relevant(c, g["relevant"]) for c in cited)
            passages = "\n\n".join(f"[{r['chunk_id']}]\n{r['text']}" for r in res["retrieved"])
            row.update(judge(s, g["question"], res["answer"], g["reference_answer"], passages))
        elif g["answerable"]:
            row.update(faithful=True, correct=False, reason="abstained on answerable question")
        rows.append(row)

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if not r["abstained"]]
    summary = {
        "answer_correctness": mean(1.0 if r["correct"] else 0.0 for r in ans),
        "faithfulness": mean(1.0 if r["faithful"] else 0.0 for r in answered),
        "citation_precision": mean(r["citation_precision"] for r in answered),
        "citation_hit_rate": mean(1.0 if r["citation_hit"] else 0.0 for r in answered),
        "abstain_rate_on_unanswerable": mean(1.0 if r["abstained"] else 0.0 for r in unans),
        "false_abstain_rate": mean(1.0 if r["abstained"] else 0.0 for r in ans),
        "invalid_citation_responses": sum(1 for r in rows if r["invalid_citations"]),
    }
    return {"summary": summary, "rows": rows}


# ---------------- report ----------------
def fmt(x) -> str:
    return "n/a" if x != x else (f"{x:.3f}" if isinstance(x, float) else str(x))


def render(report: dict) -> str:
    out = [f"# RAG eval report — {report['timestamp']}", "",
           f"Golden set: {report['golden']['total']} questions "
           f"({report['golden']['answerable']} answerable, {report['golden']['unanswerable']} unanswerable/forbidden). "
           f"Embedder `{report['config']['embed_model']}`, reranker `{report['config']['rerank_model']}`.", "",
           "## Retrieval ablation", "",
           "| chunk size | mode | recall@1 | recall@3 | recall@5 | recall@10 | MRR | p50 ms |",
           "|---|---|---|---|---|---|---|---|"]
    for r in report["ablation"]:
        s = r["summary"]
        out.append(f"| {r['chunk_size']} | {r['mode']} | " + " | ".join(
            fmt(s[k]) for k in ("recall@1", "recall@3", "recall@5", "recall@10", "mrr")) + f" | {s['p50_ms']:.0f} |")
    lk = report["leak_test"]
    out += ["", "## Permission-leak test", "",
            f"{lk['retrieved_chunks_checked']} retrieved chunks checked across {lk['users']} users × "
            f"{lk['queries']} queries × {lk['modes']} modes: **{len(lk['leaks'])} leaks** "
            f"({'PASS' if not lk['leaks'] else 'FAIL'})."]
    if report.get("generation"):
        g = report["generation"]
        out += ["", f"## Generation (chunk size {g['chunk_size']}, mode `{g['mode']}`, model `{report['config']['llm_model']}`)", "",
                "| metric | value |", "|---|---|"]
        out += [f"| {k} | {fmt(v)} |" for k, v in g["summary"].items()]
        bad = [r for r in g["rows"] if (r["answerable"] and not r.get("correct")) or (not r["answerable"] and not r["abstained"])]
        if bad:
            out += ["", "### Failures", ""]
            out += [f"- `{r['id']}` ({r.get('reason') or 'answered a question it should have abstained on'}) — trace `{r['trace_id']}`" for r in bad]
    return "\n".join(out) + "\n"


def main():
    s = Settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", type=Path, default=ROOT / "evals/golden.jsonl")
    ap.add_argument("--chunk-sizes", default="150,300,600")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--generate", action="store_true", help="run generation eval (calls Claude)")
    ap.add_argument("--gen-mode", default="hybrid_rerank")
    ap.add_argument("--gen-chunk-size", type=int, default=None, help="default: best MRR from ablation")
    a = ap.parse_args()

    golden = load_golden(a.golden)
    users = UserDirectory(s.users_file)
    acl = AclManifest(s.acl_file)
    modes = a.modes.split(",")
    report = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
              "config": {k: str(v) for k, v in vars(s).items()},
              "golden": {"total": len(golden), "answerable": sum(g["answerable"] for g in golden),
                         "unanswerable": sum(not g["answerable"] for g in golden)},
              "ablation": []}

    indexes: dict[int, Index] = {}
    try:
        for cs in [int(x) for x in a.chunk_sizes.split(",")]:
            idx = Index(ROOT / f".index/ablation_cs{cs}", s.embed_model)
            ingest(idx, s.corpus_dir, acl, cs, min(s.chunk_overlap, cs // 4))
            indexes[cs] = idx
            retriever = Retriever(idx, s)
            for mode in modes:
                r = eval_retrieval(retriever, users, golden, mode)
                report["ablation"].append({"chunk_size": cs, "mode": mode, **r})
                print(f"cs={cs:<4} {mode:<14} " + "  ".join(f"{k}={fmt(v)}" for k, v in r["summary"].items()))

        first_cs = next(iter(indexes))
        report["leak_test"] = run_leak_test(indexes[first_cs], s)
        print(f"leak test: {len(report['leak_test']['leaks'])} leaks")

        if a.generate:
            cs = a.gen_chunk_size or max(
                (r for r in report["ablation"] if r["mode"] == a.gen_mode), key=lambda r: r["summary"]["mrr"]
            )["chunk_size"]
            if cs not in indexes:
                idx = Index(ROOT / f".index/ablation_cs{cs}", s.embed_model)
                ingest(idx, s.corpus_dir, acl, cs, min(s.chunk_overlap, cs // 4))
                indexes[cs] = idx
            from rag.tracing import Tracer
            assistant = Assistant(s, indexes[cs], Tracer(s.trace_dir))
            g = eval_generation(assistant, users, golden, a.gen_mode)
            report["generation"] = {"chunk_size": cs, "mode": a.gen_mode, **g}
            print("generation:", json.dumps(g["summary"], indent=2))
    finally:
        for idx in indexes.values():
            idx.close()

    out_dir = ROOT / "evals/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out_dir / f"report-{stamp}.json").write_text(json.dumps(report, indent=2, default=str))
    (out_dir / f"report-{stamp}.md").write_text(render(report))
    print(f"\nwrote {out_dir / f'report-{stamp}.md'}")
    if report["leak_test"]["leaks"]:
        raise SystemExit("PERMISSION LEAKS DETECTED")


if __name__ == "__main__":
    main()
