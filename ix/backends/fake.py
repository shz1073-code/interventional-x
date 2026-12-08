"""Deterministic CPU fixture backend with explicit injectable outputs and failures."""
from __future__ import annotations

from collections import deque
import json
from typing import Any

from ix.backends.base import GenerationRequest, GenerationResult


class FakeBackend:
    def __init__(self, responses: dict[str, list[Any]] | None = None) -> None:
        self.responses = {key: deque(value) for key, value in (responses or {}).items()}
        self.requests: list[GenerationRequest] = []
        self.closed = False

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if self.closed:
            raise RuntimeError('backend_closed')
        self.requests.append(request)
        queue = self.responses.get(request.purpose)
        if queue:
            value = queue.popleft()
            if isinstance(value, Exception):
                raise value
        elif request.purpose == 'intent':
            value = {'query_type': 'hybrid', 'need_video': True, 'need_knowledge': True,
                     'need_metadata': False}
        elif request.purpose == 'plan':
            used = set(request.context.get('used_tools', []))
            names = [name for name in request.context['allowed_tools'] if name not in used]
            calls = [{'name': name, 'arguments': {}} for name in names
                     if name in ('inspect_video', 'retrieve_medical_knowledge')]
            value = {'calls': calls[:2], 'done': not calls}
        else:
            facts = request.context.get('facts', [])
            claims = [{key: fact[key] for key in
                       ('fact_id', 'subject', 'predicate', 'value', 'text')} for fact in facts]
            text = '\n'.join(fact['text'] for fact in facts)
            value = {'answer': text, 'explanation': text, 'next_considerations': '',
                     'limitation': '', 'claims': claims}
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        return GenerationResult(text, value if isinstance(value, dict) else None,
                                backend_mode='fake_cpu', adapter_id=request.adapter_id)

    def generate_structured(self, request: GenerationRequest,
                            schema: dict[str, Any]) -> GenerationResult:
        # Validation intentionally belongs to the caller too, to test broken remote backends.
        return self.generate(request)

    def health(self) -> dict[str, Any]:
        return {'ready': not self.closed, 'backend_mode': 'fake_cpu', 'weights_loaded': False}

    def close(self) -> None:
        self.closed = True
