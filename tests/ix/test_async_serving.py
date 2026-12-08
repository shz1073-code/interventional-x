"""CPU contracts for digest-bound images, streamed metrics, and tokenizer budgets."""
from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Iterator
from contextlib import contextmanager

from PIL import Image
import pytest

from ix.agent.context import bounded_context
from ix.backends.adapters import HTTPBackendConfig, HTTPVLLMBackendClient
from ix.backends.base import GenerationRequest
from ix.obs.runtime import sha256
from ix.serve.vllm_worker import WorkerConfig, prepare_messages


def test_local_images_are_bound_to_root_and_digest(tmp_path: Path) -> None:
    path = tmp_path / 'frame.png'
    Image.new('RGB', (8, 8)).save(path)
    part = {'type': 'image', 'path': str(path), 'sha256': sha256(path)}
    messages, images = prepare_messages([{'role': 'user', 'content': [part]}], tmp_path)
    assert messages[0]['content'] == [{'type': 'image'}]
    assert images[0].size == (8, 8)
    images[0].close()
    with pytest.raises(ValueError, match='digest'):
        prepare_messages([{'role': 'user', 'content': [{**part, 'sha256': '0' * 64}]}], tmp_path)
    (tmp_path / 'other').mkdir()
    with pytest.raises(ValueError, match='allowlist'):
        prepare_messages([{'role': 'user', 'content': [part]}], tmp_path / 'other')


def test_remote_images_and_unsafe_capacity_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='unsupported'):
        prepare_messages([{'role': 'user', 'content': [{'type': 'image_url',
                          'image_url': {'url': 'https://example.invalid/image.png'}}]}], tmp_path)
    assert WorkerConfig('deterministic', tmp_path).capacity == 1
    assert WorkerConfig('throughput', tmp_path).capacity == 4
    with pytest.raises(ValueError):
        WorkerConfig('throughput', tmp_path, port=8765)


class CodepointTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) for char in text] * 2


def test_real_token_budget_drops_history_and_does_not_count_chars_as_tokens() -> None:
    tokenizer = CodepointTokenizer()
    history = [{'answer': 'history' * 60} for _ in range(3)]
    _, _, audit = bounded_context('question', history, [], 100000, tokenizer, 512)
    assert audit['context_tokens'] <= 384 and audit['dropped_history_turns'] == 3
    assert 'context_chars' not in audit
    with pytest.raises(ValueError, match='explicit_token'):
        bounded_context('question', [], [], 1000, tokenizer)
    with pytest.raises(ValueError, match='exceeds'):
        bounded_context('question' * 100, [], [], 100000, tokenizer, 512)


@contextmanager
def streaming_server(truncated: bool = False) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert body['stream'] is True
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            events = [{'event': 'delta', 'delta': '{"ok":true}'}]
            if not truncated:
                events.append({'event': 'completed', 'text': '{"ok":true}',
                   'usage': {'prompt_tokens': 8, 'completion_tokens': 4,
                             'prompt_tokens_details': {'cached_tokens': 3}},
                   'metrics': {'ttft_ms': 12.0, 'tpot_ms': 2.0}})
            for event in events:
                self.wfile.write(('data: ' + json.dumps(event) + '\n\n').encode())
                self.wfile.flush()

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


def test_streamed_sync_async_preserve_server_timing() -> None:
    with streaming_server() as base:
        config = HTTPBackendConfig(base, 'D1_v2', '/v1/generate', stream=True)
        client = HTTPVLLMBackendClient(config)
        request = GenerationRequest((), 'test')
        result = client.generate_structured(request, {'type': 'object'})
        assert result.structured == {'ok': True}
        assert result.ttft_ms == 12 and result.tpot_ms == 2 and result.cached_tokens == 3
        assert asyncio.run(client.agenerate(request)).completion_tokens == 4


def test_incomplete_stream_is_not_a_success() -> None:
    with streaming_server(truncated=True) as base:
        config = HTTPBackendConfig(base, 'D1_v2', '/v1/generate', stream=True)
        client = HTTPVLLMBackendClient(config)
        with pytest.raises(ValueError, match='incomplete'):
            client.generate(GenerationRequest((), 'test'))
