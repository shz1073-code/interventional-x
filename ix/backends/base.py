"""Standard generation telemetry and structured output trust boundaries."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Protocol


@dataclass(frozen=True)
class GenerationRequest:
    messages: tuple[dict[str, Any], ...]
    purpose: str
    max_tokens: int = 512
    adapter_id: str | None = None
    context: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 4096:
            raise ValueError('invalid_generation_budget')
        if type(self.messages) is not tuple or any(type(msg) is not dict for msg in self.messages):
            raise ValueError('invalid_messages')


@dataclass(frozen=True)
class GenerationResult:
    text: str
    structured: dict[str, Any] | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    backend_mode: str = 'unspecified'
    adapter_id: str | None = None
    total_ms: float = 0.0
    finish_reason: str | None = None

    def __post_init__(self) -> None:
        if type(self.text) is not str:
            raise ValueError('generation_text_required')
        for value in (self.ttft_ms, self.tpot_ms, self.total_ms):
            if value is not None and (type(value) not in (int, float) or
                                      not math.isfinite(value) or value < 0):
                raise ValueError('invalid_latency_metric')
        for value in (self.prompt_tokens, self.completion_tokens, self.cached_tokens):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError('invalid_token_metric')


class ModelBackend(Protocol):
    def generate(self, request: GenerationRequest) -> GenerationResult: ...

    def generate_structured(self, request: GenerationRequest,
                            schema: dict[str, Any]) -> GenerationResult: ...

    def health(self) -> dict[str, Any]: ...

    def close(self) -> None: ...
