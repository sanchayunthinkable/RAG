"""The full query path: rewrite -> ACL-filtered hybrid retrieval -> rerank -> grounded generation."""
from __future__ import annotations

from .config import Settings
from .generation import generate, rewrite_query
from .index import Index
from .models import Hit
from .retrieval import Retriever
from .tracing import Tracer


def hit_view(h: Hit) -> dict:
    c = h.chunk
    return {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title, "section": c.section,
            "page": c.page, "score": round(h.score, 5), "debug": h.debug, "text": c.text}


class Assistant:
    def __init__(self, settings: Settings, index: Index, tracer: Tracer | None = None):
        self.s = settings
        self.index = index
        self.retriever = Retriever(index, settings)
        self.tracer = tracer or Tracer(None)

    def search(self, question: str, user_groups: set[str], mode: str | None = None, k: int | None = None) -> list[Hit]:
        return self.retriever.retrieve([question], user_groups, mode, k)

    def ask(self, question: str, user: str, user_groups: set[str], mode: str | None = None,
            rewrite: bool | None = None) -> dict:
        mode = mode or self.s.default_mode
        rewrite = self.s.query_rewrite if rewrite is None else rewrite
        tr = self.tracer.start("ask", user=user, mode=mode, question=question)
        try:
            queries = [question]
            if rewrite:
                with tr.span("rewrite") as a:
                    queries, usage = rewrite_query(self.s, question)
                    a.update(queries=queries, usage=usage)
            with tr.span("retrieve", mode=mode) as a:
                hits = self.retriever.retrieve(queries, user_groups, mode)
                a["hits"] = [{"chunk_id": h.chunk.chunk_id, **h.debug} for h in hits]
            with tr.span("generate") as a:
                result = generate(self.s, question, hits)
                a.update(abstained=result["abstained"], reason=result["abstain_reason"],
                         citations=[c["chunk_id"] for c in result["citations"]],
                         invalid_citations=result["invalid_citations"], usage=result.get("usage"))
            result["trace_id"] = tr.trace_id
            result["queries"] = queries
            result["retrieved"] = [hit_view(h) for h in hits]
            tr.finish(abstained=result["abstained"], answer=result["answer"])
            return result
        except Exception as e:
            tr.finish(error=repr(e))
            raise
