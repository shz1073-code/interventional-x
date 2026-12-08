"""Backend composition records every intent/plan/answer call without monkey patches."""
from __future__ import annotations

from typing import Any

from ix.backends.base import GenerationRequest, GenerationResult, ModelBackend
from ix.obs.tracer import Tracer


class TracedBackend:
    def __init__(self, backend: ModelBackend, tracer: Tracer) -> None:
        self.backend = backend
        self.tracer = tracer

    def _generate(self, request: GenerationRequest,
                  schema: dict[str, Any] | None) -> GenerationResult:
        with self.tracer.span(f'backend.{request.purpose}', request.messages) as span:
            attempted = request.adapter_id or getattr(
                getattr(self.backend, 'config', None), 'model_id', None)
            span.attributes['attempted_adapter_id'] = attempted
            result = self.backend.generate_structured(request, schema) if schema is not None \
                else self.backend.generate(request)
            span.tokens = {'prompt_tokens': result.prompt_tokens,
                           'completion_tokens': result.completion_tokens,
                           'cached_tokens': result.cached_tokens}
            span.attributes.update({'backend_mode': result.backend_mode,
                                    'adapter_id': result.adapter_id, 'ttft_ms': result.ttft_ms,
                                    'tpot_ms': result.tpot_ms})
            return result

    def generate(self, request: GenerationRequest) -> GenerationResult:
        return self._generate(request, None)

    def generate_structured(self, request: GenerationRequest,
                            schema: dict[str, Any]) -> GenerationResult:
        return self._generate(request, schema)

    def health(self) -> dict[str, Any]:
        return self.backend.health()

    def close(self) -> None:
        self.backend.close()
