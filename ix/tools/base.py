"""A tool result distinguishes empty success, failure, timeout and degradation."""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolContext:
    case_id: str
    question: str
    cancellation: threading.Event = field(default_factory=threading.Event)


@dataclass(frozen=True)
class ToolResult:
    name: str
    status: str
    data: dict[str, Any] | None = None
    error_code: str | None = None
    attempts: int = 1
    latency_ms: float = 0.0
    degraded_from: str | None = None


class Tool(Protocol):
    name: str
    retry_safe: bool
    timeout_seconds: float | None
    description: str
    argument_schema: dict[str, Any] | None

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]: ...

    def degrade(self, error_code: str) -> dict[str, Any] | None: ...
