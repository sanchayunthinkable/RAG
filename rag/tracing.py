"""Minimal per-request tracing: every stage is a timed span; one JSON line per request in
traces/YYYY-MM-DD.jsonl. The trace_id is returned to the client so feedback can be
joined back to the exact retrieval/generation that produced an answer.

To ship traces to Langfuse or Phoenix instead, replace Trace.finish() with an exporter
(both accept OpenTelemetry spans).
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class Trace:
    def __init__(self, sink: "Tracer", name: str, attrs: dict):
        self.sink = sink
        self.trace_id = uuid.uuid4().hex
        self.record = {
            "trace_id": self.trace_id,
            "name": name,
            "ts": datetime.now(timezone.utc).isoformat(),
            "attrs": attrs,
            "spans": [],
        }
        self._t0 = time.perf_counter()

    @contextmanager
    def span(self, name: str, **attrs):
        t = time.perf_counter()
        s = {"name": name, "attrs": attrs}
        try:
            yield s["attrs"]
        except Exception as e:
            s["error"] = repr(e)
            raise
        finally:
            s["ms"] = round((time.perf_counter() - t) * 1000, 1)
            self.record["spans"].append(s)

    def finish(self, **attrs):
        self.record["attrs"].update(attrs)
        self.record["total_ms"] = round((time.perf_counter() - self._t0) * 1000, 1)
        self.sink.write(self.record)


class Tracer:
    def __init__(self, trace_dir: Path | None):
        self.dir = trace_dir
        self._lock = threading.Lock()
        if trace_dir:
            trace_dir.mkdir(parents=True, exist_ok=True)

    def start(self, name: str, **attrs) -> Trace:
        return Trace(self, name, attrs)

    def write(self, record: dict):
        if not self.dir:
            return
        path = self.dir / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
        with self._lock, path.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")
