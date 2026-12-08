"""Actual ephemeral loopback HTTP/SSE, persistent state and CPU backend-client contracts."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Iterator
import urllib.error
import urllib.request

import pytest

from ix.backends.adapters import HTTPBackendConfig, HTTPVLLMBackendClient
from ix.backends.base import GenerationRequest
from ix.backends.fake import FakeBackend
from ix.obs.turn_state import StateConflict, TurnState
from ix.serve.app import AdmissionError, Application, HTTPConfig, make_server


def test_sqlite_append_only_conflicts_and_recovery(tmp_path: Path) -> None:
    store = TurnState(tmp_path / 'events.sqlite')
    session = store.create_session('case-a')
    first = store.append(**session, turn_id='t', expected_revision=0,
                         stage='preflight', state='running', payload={'test': True})
    assert first.revision == 1
    with pytest.raises(StateConflict):
        store.append(**session, turn_id='t', expected_revision=0,
                     stage='intent', state='running', payload={})
    with pytest.raises(StateConflict) as error:
        store.bind(session['session_id'], 'case-b')
    assert error.value.status_code == 409
    with store.connect() as db:
        assert db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
        with pytest.raises(sqlite3.IntegrityError, match='append_only'):
            db.execute("UPDATE events SET state='changed'")
        with pytest.raises(sqlite3.IntegrityError, match='append_only'):
            db.execute('DELETE FROM events')
    reopened = TurnState(store.path)
    assert reopened.recover_incomplete() == ['t']
    assert reopened.events('t')[-1].state == 'interrupted'
    assert reopened.recover_incomplete() == []
    with pytest.raises(StateConflict):
        reopened.append(**session, turn_id='t', expected_revision=2,
                        stage='resume', state='running', payload={})


def test_sqlite_optimistic_lock_has_one_concurrent_winner(tmp_path: Path) -> None:
    store = TurnState(tmp_path / 'events.sqlite')
    session = store.create_session('case-a')

    def append(index: int) -> bool:
        try:
            store.append(**session, turn_id='t', expected_revision=0,
                         stage='preflight', state='running', payload={'i': index})
            return True
        except StateConflict:
            return False

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sum(executor.map(append, range(2))) == 1


@contextmanager
def live_app(engine: Any, tmp_path: Path) -> Iterator[tuple[Application, str]]:
    app = Application(engine, TurnState(tmp_path / 'turns.sqlite'))
    server = make_server(app)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield app, f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown()
        server.server_close()
        worker.join(2)
        app.close()


def post(base: str, path: str, body: dict[str, Any],
         headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    request = urllib.request.Request(base + path, json.dumps(body).encode(),
                                     {'Content-Type': 'application/json', **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_real_http_session_followup_sse_replay_and_cross_case(harness: Callable,
                                                            tmp_path: Path) -> None:
    backend = FakeBackend()
    engine = harness(backend)
    with live_app(engine, tmp_path) as (app, base):
        with urllib.request.urlopen(base + '/health') as response:
            assert json.load(response)['backend']['weights_loaded'] is False
        code, data = post(base, '/sessions', {'case_id': 'case-a'})
        assert code == 201
        session = json.loads(data)
        body = {**session, 'turn_id': 't', 'question': 'Explain this sequence'}
        code, data = post(base, '/api/v4/stream', body)
        assert code == 200 and b'event: completed' in data
        events = [json.loads(line[6:]) for line in data.decode().splitlines()
                  if line.startswith('data: ')]
        assert [row['revision'] for row in events] == list(range(1, 11))
        assert events[-1]['payload_json']['stages'][-1] == 'render'
        calls = len(backend.requests)
        code, replay = post(base, '/api/v4/stream', body, {'Last-Event-ID': '6'})
        assert code == 200 and b'id: 7\n' in replay and b'id: 6\n' not in replay
        assert len(backend.requests) == calls
        assert post(base, '/api/v4/stream', body, {'Last-Event-ID': '99'})[0] == 400
        assert post(base, '/api/v4/turn', {**body, 'question': 'different'})[0] == 409
        assert post(base, '/api/v4/turn', {**body, 'case_id': 'case-b'})[0] == 409
        code, reply = post(base, '/api/v4/turn', {**body, 'turn_id': 'followup'})
        assert code == 200 and json.loads(reply)['payload_json']['history']
        assert app.store.events('t')[-1].state == 'completed'


def test_http_size_origin_schema_and_reserved_ports(harness: Callable, tmp_path: Path) -> None:
    engine = harness()
    with live_app(engine, tmp_path) as (app, base):
        assert post(base, '/sessions', {'case_id': 'case-a'},
                    {'Origin': 'http://evil.invalid'})[0] == 403
        assert post(base, '/sessions', {'case_id': 'case-a', 'extra': 1})[0] == 400
        assert post(base, '/sessions', {'case_id': 'case-a', 'x': 'a' * 70000})[0] == 413
        for port in (8765,):
            with pytest.raises(ValueError, match='reserved'):
                make_server(app, port)


def test_admission_rejects_concurrency_without_duplicate_turn(harness: Callable,
                                                            tmp_path: Path) -> None:
    engine = harness()
    release = threading.Event()
    entered = threading.Event()
    original = engine.run

    def paused(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(2)
        return original(*args, **kwargs)

    engine.run = paused
    app = Application(engine, TurnState(tmp_path / 'turns.sqlite'), HTTPConfig(max_inflight=1))
    session = app.store.create_session('case-a')
    body = {**session, 'turn_id': 'a', 'question': 'q'}
    try:
        app.start(body)
        assert entered.wait(1)
        app.start(body)
        with pytest.raises(StateConflict):
            app.start({**body, 'turn_id': 'other'})
        another = app.store.create_session('case-a')
        with pytest.raises(AdmissionError):
            app.start({**another, 'turn_id': 'b', 'question': 'q'})
    finally:
        release.set()
        assert app.turn(body)[0] == 200
        app.close()


def test_restart_replays_completed_without_regeneration(harness: Callable, tmp_path: Path) -> None:
    engine = harness()
    store = TurnState(tmp_path / 'turns.sqlite')
    app = Application(engine, store)
    session = store.create_session('case-a')
    body = {**session, 'turn_id': 't', 'question': 'q'}
    assert app.turn(body)[0] == 200
    with pytest.raises(StateConflict, match='owned'):
        Application(engine, TurnState(store.path))
    app.close()
    restarted = Application(engine, TurnState(store.path))
    before = len(engine.backend.backend.requests)
    restarted.start(body, 9)
    assert b'event: completed' in b''.join(restarted.stream(body, 9))
    assert len(engine.backend.backend.requests) == before
    restarted.close()


def test_http_backend_sync_async_and_unknown_ttft(harness: Callable, tmp_path: Path) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    paths = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ready":true}')

        def do_POST(self) -> None:
            paths.append(self.path)
            json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({'choices': [{'message': {'content': '{"ok":true}'}}],
                            'usage': {'prompt_tokens': 8, 'completion_tokens': 3,
                                      'prompt_tokens_details': {'cached_tokens': 2}}}).encode())

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = HTTPVLLMBackendClient(HTTPBackendConfig(
                                       f'http://127.0.0.1:{server.server_port}', 'test-model'))
        result = client.generate_structured(GenerationRequest((), 'answer'), {'type': 'object'})
        assert result.structured == {'ok': True} and result.cached_tokens == 2
        assert result.ttft_ms is None and result.tpot_ms is None
        assert asyncio.run(client.agenerate(GenerationRequest((), 'answer'))).prompt_tokens == 8
        assert client.health()['ready'] and paths == ['/v1/chat/completions'] * 2
        client.close()
        with pytest.raises(RuntimeError):
            client.generate(GenerationRequest((), 'answer'))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


def test_sse_first_event_arrives_before_execution_finishes(harness: Callable,
                                                         tmp_path: Path) -> None:
    engine = harness()
    entered = threading.Event()
    release = threading.Event()
    original = engine.run

    def paused(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(3)
        return original(*args, **kwargs)

    engine.run = paused
    with live_app(engine, tmp_path) as (app, base):
        session = app.store.create_session('case-a')
        body = {**session, 'turn_id': 'live', 'question': 'q'}
        request = urllib.request.Request(base + '/api/v4/stream', json.dumps(body).encode(),
                                         {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                assert entered.wait(1)
                assert response.readline() == b'id: 1\n'
                assert response.readline() == b'event: accepted\n'
                assert app.store.events('live')[-1].state == 'running'
                release.set()
                assert b'event: completed' in response.read()
        finally:
            release.set()
