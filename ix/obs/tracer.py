"""Thread-safe JSONL spans with immutable root provenance and nested parent IDs."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any, Iterator
import uuid

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    _fcntl = None  # type: ignore[assignment]


def digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    stage: str
    input_sha256: str
    start_ms: float
    status: str = 'ok'
    tokens: dict[str, int | None] = field(default_factory=dict)
    attributes: dict[str, Any] = field(default_factory=dict)


class Tracer:
    def __init__(self, path: Path, git_sha: str, profile_sha256: str,
                 registry_sha256: str) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.provenance = {'git_sha': git_sha, 'profile_sha256': profile_sha256,
                           'registry_sha256': registry_sha256}
        self.parent: ContextVar[Span | None] = ContextVar(f'trace-{id(self)}', default=None)
        self.lock = threading.Lock()

    @contextmanager
    def span(self, stage: str, inputs: Any = None) -> Iterator[Span]:
        parent = self.parent.get()
        span = Span(parent.trace_id if parent else uuid.uuid4().hex, uuid.uuid4().hex,
                    parent.span_id if parent else None, stage, digest(inputs), time.time() * 1000)
        if parent is None:
            span.attributes.update(self.provenance)
        token = self.parent.set(span)
        started = time.perf_counter()
        try:
            try:
                yield span
            except BaseException as error:
                span.status = 'error'
                span.attributes['error_type'] = type(error).__name__
                raise
            finally:
                row = {**asdict(span), 'latency_ms': (time.perf_counter() - started) * 1000}
                serialized = json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'
                with self.lock, self.path.open('a', encoding='utf-8') as stream:
                    if _fcntl is not None:
                        _fcntl.flock(stream, _fcntl.LOCK_EX)
                    try:
                        stream.write(serialized)
                        stream.flush()
                    finally:
                        if _fcntl is not None:
                            _fcntl.flock(stream, _fcntl.LOCK_UN)
        finally:
            self.parent.reset(token)
