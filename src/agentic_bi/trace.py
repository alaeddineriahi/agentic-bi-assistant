"""Audit trail: one JSON line per agent step (who did what, how long, outcome)."""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


class AuditLog:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.run_id = uuid.uuid4().hex[:10]
        self.events: list[dict] = []

    def record(self, agent: str, **fields) -> None:
        event = {"run_id": self.run_id, "ts": round(time.time(), 3), "agent": agent, **fields}
        self.events.append(event)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    @contextmanager
    def step(self, agent: str, **fields):
        t0 = time.perf_counter()
        out: dict = {}
        try:
            yield out
            self.record(agent, status="ok", ms=round(1000 * (time.perf_counter() - t0)), **fields, **out)
        except Exception as e:  # recorded, then re-raised
            self.record(agent, status="error", error=str(e), ms=round(1000 * (time.perf_counter() - t0)), **fields)
            raise
