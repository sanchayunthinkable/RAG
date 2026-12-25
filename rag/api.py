"""FastAPI service.

    uvicorn rag.api:app --reload

Auth here is a demo: the caller identifies itself with the `X-User` header and groups
come from data/users.yaml. In production, derive the user from a verified token (OIDC/JWT)
and take groups from its claims; never trust a client-supplied group list.
"""
from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .acl import AclManifest, UserDirectory
from .assistant import Assistant, hit_view
from .config import ROOT, Settings
from .index import Index
from .ingest import ingest
from .retrieval import MODES
from .tracing import Tracer

settings = Settings()
state: dict = {}
_ingest_lock = threading.Lock()
FEEDBACK_FILE = ROOT / "evals/feedback.jsonl"


@asynccontextmanager
async def lifespan(app: FastAPI):
    index = Index(settings.index_dir, settings.embed_model)
    if index.stats()["docs"] == 0:
        ingest(index, settings.corpus_dir, AclManifest(settings.acl_file), settings.chunk_size, settings.chunk_overlap)
    state["index"] = index
    state["users"] = UserDirectory(settings.users_file)
    state["assistant"] = Assistant(settings, index, Tracer(settings.trace_dir))
    yield
    index.close()


app = FastAPI(title="RAG Knowledge Assistant", lifespan=lifespan)


def current_user(x_user: str = Header(..., description="Demo identity header")) -> tuple[str, set[str]]:
    groups = state["users"].groups(x_user)
    if groups is None:
        raise HTTPException(401, "Unknown user")
    return x_user, groups


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: str | None = None
    rewrite: bool | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: str | None = None
    k: int = Field(default=10, ge=1, le=50)


class Feedback(BaseModel):
    trace_id: str
    question: str
    rating: int = Field(description="1 = helpful, -1 = not helpful")
    comment: str | None = None
    expected_answer: str | None = None


def _check_mode(mode: str | None):
    if mode is not None and mode not in MODES:
        raise HTTPException(422, f"mode must be one of {MODES}")


@app.get("/health")
def health():
    return {"ok": True, **state["index"].stats()}


@app.post("/ask")
def ask(req: AskRequest, who=Depends(current_user)):
    _check_mode(req.mode)
    user, groups = who
    return state["assistant"].ask(req.question, user, groups, req.mode, req.rewrite)


@app.post("/search")
def search(req: SearchRequest, who=Depends(current_user)):
    _check_mode(req.mode)
    _, groups = who
    return [hit_view(h) for h in state["assistant"].search(req.query, groups, req.mode, req.k)]


@app.post("/admin/reindex")
def reindex(who=Depends(current_user)):
    user, groups = who
    if "admin" not in groups:
        raise HTTPException(403, "admin only")
    if not _ingest_lock.acquire(blocking=False):
        raise HTTPException(409, "reindex already running")
    try:
        return ingest(state["index"], settings.corpus_dir, AclManifest(settings.acl_file),
                      settings.chunk_size, settings.chunk_overlap)
    finally:
        _ingest_lock.release()


@app.post("/feedback")
def feedback(fb: Feedback, who=Depends(current_user)):
    user, _ = who
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with FEEDBACK_FILE.open("a") as f:
        f.write(json.dumps({**fb.model_dump(), "user": user, "ts": datetime.now(timezone.utc).isoformat()}) + "\n")
    return {"ok": True}
