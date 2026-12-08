"""HF stream-driver adapter and HTTP client shells, with no model-runtime imports."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
import json
import time
from typing import Any, Iterable, Protocol
import urllib.request
from urllib.parse import urlsplit

from ix.backends.base import GenerationRequest, GenerationResult
from ix.config.validation import parse_structured


@dataclass(frozen=True)
class TokenChunk:
    text: str
    token_count: int = 1
    prompt_tokens: int | None = None
    cached_tokens: int | None = None


class HFStreamDriver(Protocol):
    def stream(self, request: GenerationRequest) -> Iterable[TokenChunk]: ...

    def health(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


class HFBackendAdapter:
    """Own timing around an injected stream driver, never patch model.generate."""

    def __init__(self, driver: HFStreamDriver) -> None:
        self.driver = driver

    def generate(self, request: GenerationRequest) -> GenerationResult:
        started = time.perf_counter()
        first = None
        pieces = []
        completion = 0
        prompt = cached = None
        for chunk in self.driver.stream(request):
            if chunk.token_count > 0 and first is None:
                first = time.perf_counter()
            pieces.append(chunk.text)
            completion += chunk.token_count
            prompt = chunk.prompt_tokens if chunk.prompt_tokens is not None else prompt
            cached = chunk.cached_tokens if chunk.cached_tokens is not None else cached
        ended = time.perf_counter()
        return GenerationResult(''.join(pieces), ttft_ms=(first - started) * 1000
                                if first is not None else None,
                                tpot_ms=(ended - first) * 1000 / (completion - 1)
                                if first is not None and completion > 1 else None,
                                prompt_tokens=prompt, completion_tokens=completion,
                                cached_tokens=cached, backend_mode='hf_injected_stream',
                                adapter_id=request.adapter_id, total_ms=(ended - started) * 1000)

    def generate_structured(self, request: GenerationRequest,
                            schema: dict[str, Any]) -> GenerationResult:
        constrained = replace(request, context={**request.context, 'response_schema': schema})
        result = self.generate(constrained)
        return replace(result, structured=parse_structured(result.text, schema))

    def health(self) -> dict[str, Any]:
        return self.driver.health()

    def close(self) -> None:
        self.driver.close()


@dataclass(frozen=True)
class HTTPBackendConfig:
    base_url: str
    model_id: str
    endpoint: str = '/v1/chat/completions'
    timeout_seconds: float = 30.0
    max_response_bytes: int = 2 * 1024 * 1024
    stream: bool = False

    def __post_init__(self) -> None:
        url = urlsplit(self.base_url)
        if url.scheme not in ('http', 'https') or not url.hostname or url.username or url.query:
            raise ValueError('invalid_backend_url')
        if self.endpoint not in ('/v1/chat/completions', '/v1/generate'):
            raise ValueError('invalid_backend_endpoint')
        if self.timeout_seconds <= 0 or self.max_response_bytes <= 0:
            raise ValueError('invalid_http_limits')


class HTTPVLLMBackendClient:
    def __init__(self, config: HTTPBackendConfig) -> None:
        self.config = config
        self.closed = False

    def _request(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.closed:
            raise RuntimeError('backend_closed')
        request = urllib.request.Request(self.config.base_url.rstrip('/') + path,
                    data=json.dumps(body).encode() if body is not None else None,
                    headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
            value = response.read(self.config.max_response_bytes + 1)
        if len(value) > self.config.max_response_bytes:
            raise ValueError('backend_response_too_large')
        return json.loads(value) if value else {'ready': True}

    def _generate(self, request: GenerationRequest,
                  schema: dict[str, Any] | None = None) -> GenerationResult:
        started = time.perf_counter()
        body = {'model': request.adapter_id or self.config.model_id,
                'messages': list(request.messages), 'max_tokens': request.max_tokens,
                'temperature': 0, 'stream': self.config.stream}
        if schema is not None:
            body['response_format'] = {'type': 'json_schema', 'json_schema': {
                'name': request.purpose, 'strict': True, 'schema': schema}}
        if self.config.stream:
            value = self._stream(body)
        else:
            value = self._request(self.config.endpoint, body)
        text = value['choices'][0]['message']['content'] if 'choices' in value else value['text']
        usage = value.get('usage', {})
        # Non-streaming HTTP cannot honestly measure TTFT/TPOT; unknown stays null.
        timing = value.get('metrics', {}) if self.config.stream else {}
        result = GenerationResult(text, ttft_ms=timing.get('ttft_ms'),
                    tpot_ms=timing.get('tpot_ms'), prompt_tokens=usage.get('prompt_tokens'),
                    completion_tokens=usage.get('completion_tokens'),
                    cached_tokens=usage.get('prompt_tokens_details', {}).get('cached_tokens'),
                    backend_mode='http_vllm', adapter_id=request.adapter_id or self.config.model_id,
                    finish_reason=value.get('finish_reason'),
                    total_ms=(time.perf_counter() - started) * 1000)
        return replace(result, structured=parse_structured(text, schema)) if schema else result

    def _stream(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.closed:
            raise RuntimeError('backend_closed')
        request = urllib.request.Request(self.config.base_url.rstrip('/') + self.config.endpoint,
                    data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        size = 0
        pieces = []
        final = None
        with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
            if 'text/event-stream' not in response.headers.get('Content-Type', ''):
                raise ValueError('expected_backend_event_stream')
            while True:
                line = response.readline(self.config.max_response_bytes + 1)
                if not line:
                    break
                size += len(line)
                if size > self.config.max_response_bytes:
                    raise ValueError('backend_response_too_large')
                if not line.startswith(b'data: '):
                    continue
                event = json.loads(line[6:])
                if event.get('event') == 'error':
                    raise RuntimeError('backend_stream_error: ' + event.get('code', 'unknown'))
                if event.get('event') == 'delta':
                    pieces.append(event['delta'])
                elif event.get('event') == 'completed':
                    if final is not None:
                        raise ValueError('duplicate_stream_completion')
                    final = event
        if final is None or ''.join(pieces) != final['text']:
            raise ValueError('incomplete_or_inconsistent_stream')
        return final

    def generate(self, request: GenerationRequest) -> GenerationResult:
        return self._generate(request)

    def generate_structured(self, request: GenerationRequest,
                            schema: dict[str, Any]) -> GenerationResult:
        return self._generate(request, schema)

    async def agenerate(self, request: GenerationRequest) -> GenerationResult:
        return await asyncio.to_thread(self.generate, request)

    async def agenerate_structured(self, request: GenerationRequest,
                                   schema: dict[str, Any]) -> GenerationResult:
        return await asyncio.to_thread(self.generate_structured, request, schema)

    def health(self) -> dict[str, Any]:
        return self._request('/health')

    def close(self) -> None:
        self.closed = True
