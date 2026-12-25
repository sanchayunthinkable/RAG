"""Turn negative user feedback into candidate eval cases for human labeling.

    python -m evals.feedback_to_cases

Reads evals/feedback.jsonl, joins each thumbs-down with its trace (to recover the user and
what was retrieved), and appends unlabeled cases to evals/candidates.jsonl. A human then
fills in `answerable`, `reference_answer` and `relevant` and moves them into golden.jsonl.
"""
from __future__ import annotations

import json

from rag.config import ROOT, Settings


def main():
    s = Settings()
    fb_path = ROOT / "evals/feedback.jsonl"
    out_path = ROOT / "evals/candidates.jsonl"
    if not fb_path.exists():
        print("no feedback yet")
        return
    traces = {}
    for f in sorted(s.trace_dir.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            t = json.loads(line)
            traces[t["trace_id"]] = t
    existing = set()
    if out_path.exists():
        existing = {json.loads(l)["source_trace"] for l in out_path.read_text().splitlines() if l.strip()}
    added = 0
    with out_path.open("a") as out:
        for line in fb_path.read_text().splitlines():
            fb = json.loads(line)
            if fb["rating"] >= 0 or fb["trace_id"] in existing:
                continue
            t = traces.get(fb["trace_id"], {})
            retrieved = next((sp["attrs"].get("hits") for sp in t.get("spans", []) if sp["name"] == "retrieve"), [])
            out.write(json.dumps({
                "id": f"fb-{fb['trace_id'][:8]}", "user": fb["user"], "question": fb["question"],
                "answerable": None, "reference_answer": fb.get("expected_answer"), "relevant": [],
                "source_trace": fb["trace_id"], "user_comment": fb.get("comment"),
                "model_answer": t.get("attrs", {}).get("answer"),
                "retrieved_chunk_ids": [h["chunk_id"] for h in retrieved or []],
            }) + "\n")
            added += 1
    print(f"added {added} candidate cases to {out_path}")


if __name__ == "__main__":
    main()
