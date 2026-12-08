"""Bounded admission, server-bound cases and persisted SSE replay over injected execution."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import fcntl
import threading
import time
from typing import Any, Iterator

from ix.agent.orchestrator import Orchestrator, TurnRequest
from ix.obs.tracer import digest
from ix.obs.turn_state import StateConflict, TurnState


class AdmissionError(ValueError):
    status_code = 429


@dataclass(frozen=True)
class HTTPConfig:
    max_body_bytes: int = 65536
    max_inflight: int = 2
    max_connections: int = 16
    request_timeout_seconds: float = 30.0
    stream_timeout_seconds: float = 60.0

    def __post_init__(self) -> None:
        if (type(self.max_body_bytes) is not int or self.max_body_bytes <= 0 or
                type(self.max_inflight) is not int or self.max_inflight <= 0 or
                type(self.max_connections) is not int or self.max_connections < self.max_inflight or
                self.request_timeout_seconds <= 0 or self.stream_timeout_seconds <= 0):
            raise ValueError('invalid_http_limits')


class Application:
    def __init__(self, orchestrator: Orchestrator, store: TurnState,
                 config: HTTPConfig = HTTPConfig()) -> None:
        self.orchestrator = orchestrator
        self.store = store
        self.config = config
        self.lease = store.path.with_suffix('.owner.lock').open('a')
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lease.close()
            raise StateConflict('state_store_already_owned') from None
        self.recovered = store.recover_incomplete()
        self.closed = False
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.slots = threading.BoundedSemaphore(config.max_inflight)
        self.workers: dict[str, threading.Thread] = {}
        self.active_sessions: set[str] = set()

    def validate_body(self, body: dict[str, Any]) -> None:
        required = {'session_id', 'case_id', 'turn_id', 'question'}
        if type(body) is not dict or set(body) - required - {'metadata_fields'} or \
                not required <= set(body):
            raise ValueError('turn_request_schema')
        for key in required:
            if type(body[key]) is not str or not body[key] or len(body[key]) > 12000:
                raise ValueError(f'invalid_{key}')
        if any(len(body[key]) > 128 for key in ('session_id', 'case_id', 'turn_id')):
            raise ValueError('identity_too_long')
        if 'metadata_fields' in body and (type(body['metadata_fields']) is not list or
                any(type(item) is not str for item in body['metadata_fields'])):
            raise ValueError('invalid_metadata_fields')
        self.store.bind(body['session_id'], body['case_id'])
        self.orchestrator.cases.get(body['case_id'])

    def start(self, body: dict[str, Any], last_event_id: int = 0) -> None:
        if self.closed:
            raise StateConflict('application_closed')
        self.validate_body(body)
        if type(last_event_id) is not int or last_event_id < 0:
            raise ValueError('invalid_last_event_id')
        with self.lock:
            prior = self.store.events(body['turn_id'])
            if prior:
                first = prior[0]
                if first.session_id != body['session_id'] or first.case_id != body['case_id']:
                    raise StateConflict('turn_case_mismatch')
                if first.payload_json['request_sha256'] != digest(body):
                    raise StateConflict('idempotency_payload_mismatch')
                if last_event_id > prior[-1].revision:
                    raise ValueError('last_event_id_ahead_of_log')
                return
            if last_event_id:
                raise ValueError('cannot_resume_unknown_turn')
            if body['session_id'] in self.active_sessions:
                raise StateConflict('session_turn_in_progress')
            if not self.slots.acquire(blocking=False):
                raise AdmissionError('concurrent_admission_limit')
            try:
                self.store.append(body['session_id'], body['case_id'], body['turn_id'], 0,
                                  'accepted', 'running', {'request_sha256': digest(body),
                                  'turn_id': body['turn_id']})
                self.active_sessions.add(body['session_id'])
                worker = threading.Thread(target=self._execute, args=(dict(body),), daemon=True)
                self.workers[body['turn_id']] = worker
                worker.start()
            except Exception:
                self.active_sessions.discard(body['session_id'])
                self.slots.release()
                raise

    def _execute(self, body: dict[str, Any]) -> None:
        revision = 1

        def append(stage: str, state: str, payload: dict[str, Any]) -> None:
            nonlocal revision
            with self.changed:
                event = self.store.append(body['session_id'], body['case_id'], body['turn_id'],
                                          revision, stage, state, payload)
                revision = event.revision
                self.changed.notify_all()

        try:
            history = self.store.history(body['session_id'], body['case_id'],
                                          self.orchestrator.profile.context_max_turns)
            result = self.orchestrator.run(TurnRequest(**body, history=history),
                                           lambda stage, payload: append(stage, 'running', payload))
            append('completed', 'completed', result)
        except Exception as error:
            append('failed', 'failed', {'error_code': type(error).__name__, 'message': str(error)})
        finally:
            with self.changed:
                self.active_sessions.discard(body['session_id'])
                self.workers.pop(body['turn_id'], None)
                self.slots.release()
                self.changed.notify_all()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            workers = list(self.workers.values())
        deadline = time.monotonic() + self.config.request_timeout_seconds
        for worker in workers:
            worker.join(max(0.0, deadline - time.monotonic()))
        with self.lock:
            if self.workers:
                raise StateConflict('active_turns_on_shutdown')
            if not self.lease.closed:
                fcntl.flock(self.lease, fcntl.LOCK_UN)
                self.lease.close()

    def turn(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        self.start(body)
        deadline = time.monotonic() + self.config.request_timeout_seconds
        with self.changed:
            while time.monotonic() < deadline:
                events = self.store.events(body['turn_id'])
                if events[-1].state != 'running':
                    return 200, asdict(events[-1])
                self.changed.wait(min(0.1, max(0.0, deadline - time.monotonic())))
        return 202, {'turn_id': body['turn_id'], 'state': 'running'}

    def stream(self, body: dict[str, Any], after: int = 0) -> Iterator[bytes]:
        deadline = time.monotonic() + self.config.stream_timeout_seconds
        while time.monotonic() < deadline:
            events = self.store.events(body['turn_id'], after)
            for event in events:
                encoded = json.dumps(asdict(event), ensure_ascii=False)
                yield f'id: {event.revision}\nevent: {event.stage}\ndata: {encoded}\n\n'.encode()
                after = event.revision
                if event.state != 'running':
                    return
            latest = self.store.events(body['turn_id'])
            if latest and latest[-1].state != 'running' and latest[-1].revision <= after:
                return
            with self.changed:
                self.changed.wait(0.1)
        yield b'event: reconnect\ndata: {"reason":"stream_deadline"}\n\n'


def make_server(app: Application, port: int = 0) -> ThreadingHTTPServer:
    """Bind loopback and an OS-selected ephemeral port by default; no production defaults."""
    if port == 8765:
        raise ValueError('reserved_service_port')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def send_json(self, status: int, value: dict[str, Any]) -> None:
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == '/health':
                self.send_json(200, {'status': 'ok', 'backend': app.orchestrator.backend.health()})
            else:
                self.send_json(404, {'error': 'not_found'})

        def do_POST(self) -> None:
            try:
                expected = {f'127.0.0.1:{self.server.server_port}',
                            f'localhost:{self.server.server_port}'}
                host = self.headers.get('Host', '')
                origin = self.headers.get('Origin')
                if host not in expected or (origin and origin not in
                                           {f'http://{item}' for item in expected}):
                    self.send_json(403, {'error': 'same_origin_required'})
                    return
                if self.headers.get('Transfer-Encoding'):
                    self.send_json(400, {'error': 'chunked_body_not_supported'})
                    return
                length = int(self.headers.get('Content-Length', '-1'))
                if length < 0 or length > app.config.max_body_bytes:
                    self.send_json(413, {'error': 'request_body_limit'})
                    return
                self.connection.settimeout(app.config.request_timeout_seconds)
                body = json.loads(self.rfile.read(length))
                if self.path == '/sessions':
                    if type(body) is not dict or set(body) != {'case_id'}:
                        raise ValueError('session_schema')
                    app.orchestrator.cases.get(body['case_id'])
                    self.send_json(201, app.store.create_session(body['case_id']))
                elif self.path == '/api/v4/turn':
                    code, result = app.turn(body)
                    self.send_json(code, result)
                elif self.path == '/api/v4/stream':
                    after = int(self.headers.get('Last-Event-ID', '0'))
                    app.start(body, after)
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                    self.send_header('Cache-Control', 'no-cache')
                    self.end_headers()
                    for event in app.stream(body, after):
                        self.wfile.write(event)
                        self.wfile.flush()
                else:
                    self.send_json(404, {'error': 'not_found'})
            except (BrokenPipeError, ConnectionResetError):
                return
            except (ValueError, KeyError, TypeError) as error:
                self.send_json(getattr(error, 'status_code', 400), {'error': str(error)})
            except Exception as error:
                self.send_json(500, {'error': type(error).__name__})

    class BoundedServer(ThreadingHTTPServer):
        daemon_threads = True

        def __init__(self) -> None:
            self.connections = threading.BoundedSemaphore(app.config.max_connections)
            super().__init__(('127.0.0.1', port), Handler)

        def process_request(self, request: Any, client_address: Any) -> None:
            if not self.connections.acquire(blocking=False):
                try:
                    request.sendall(b'HTTP/1.0 429 Too Many Requests\r\nContent-Length: 0\r\n\r\n')
                finally:
                    self.shutdown_request(request)
                return
            try:
                super().process_request(request, client_address)
            except Exception:
                self.connections.release()
                raise

        def process_request_thread(self, request: Any, client_address: Any) -> None:
            try:
                super().process_request_thread(request, client_address)
            finally:
                self.connections.release()

    return BoundedServer()
