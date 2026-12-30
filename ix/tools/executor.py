"""Bounded workers, per-tool deadlines, retries and a half-open sliding-window breaker."""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextvars import copy_context
from dataclasses import dataclass, field
import json
import threading
import time
from typing import Any, Callable

from ix.config.schema import ToolPolicy
from ix.config.validation import validate
from ix.tools.base import Tool, ToolContext, ToolResult


@dataclass
class Circuit:
    failures: deque[float] = field(default_factory=deque)
    open_until: float = 0.0
    probing: bool = False


class ToolExecutor:
    def __init__(self, tools: list[Tool], policy: ToolPolicy,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.tools = {tool.name: tool for tool in tools}
        if len(self.tools) != len(tools):
            raise ValueError('duplicate_tool_name')
        self.policy = policy
        self.clock = clock
        self.circuits = {name: Circuit() for name in self.tools}
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(policy.max_workers)
        self.pool = ThreadPoolExecutor(max_workers=policy.max_workers, thread_name_prefix='ix-tool')

    def catalog(self, allowed: list[str]) -> list[dict[str, Any]]:
        return [{'name': name, 'description': self.tools[name].description,
                 'parameters': self.tools[name].argument_schema or {'type': 'object'}}
                for name in allowed]

    def _admit(self, name: str) -> tuple[bool, bool]:
        with self.lock:
            circuit = self.circuits[name]
            now = self.clock()
            boundary = now - self.policy.breaker_window_seconds
            while circuit.failures and circuit.failures[0] < boundary:
                circuit.failures.popleft()
            if circuit.open_until:
                if now < circuit.open_until or circuit.probing:
                    return False, False
                circuit.probing = True
                return True, True
            return True, False

    def _record(self, name: str, success: bool, probe: bool) -> None:
        with self.lock:
            circuit = self.circuits[name]
            if success:
                if probe:
                    circuit.failures.clear()
                    circuit.open_until = 0
            else:
                now = self.clock()
                circuit.failures.append(now)
                if probe or len(circuit.failures) >= self.policy.breaker_failures:
                    circuit.open_until = now + self.policy.breaker_cooldown_seconds
            if probe:
                circuit.probing = False

    def _release_probe(self, name: str, probe: bool) -> None:
        if probe:
            with self.lock:
                self.circuits[name].probing = False

    def _failure(self, tool: Tool, code: str, attempts: int, started: float) -> ToolResult:
        try:
            fallback = tool.degrade(code)
            if fallback is not None and (type(fallback) is not dict or
                    len(json.dumps(fallback, allow_nan=False).encode()) >
                    self.policy.max_result_bytes):
                fallback = None
        except Exception:
            fallback = None
        if fallback is not None:
            return ToolResult(tool.name, 'degraded', fallback, code, attempts,
                              (self.clock() - started) * 1000, degraded_from=code)
        return ToolResult(tool.name, code, None, code, attempts,
                          (self.clock() - started) * 1000)

    def execute(self, name: str, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        started = self.clock()
        if name not in self.tools:
            return ToolResult(name, 'rejected', error_code='unknown_tool', attempts=0)
        tool = self.tools[name]
        try:
            validate(arguments, tool.argument_schema or {'type': 'object'})
        except ValueError:
            return ToolResult(name, 'rejected', error_code='argument_schema', attempts=0)
        admitted, probe = self._admit(name)
        if not admitted:
            return self._failure(tool, 'circuit_open', 0, started)
        attempts = 1 + (self.policy.retries if tool.retry_safe else 0)
        code = 'error'
        last_status: str | None = None
        last_data: dict[str, Any] | None = None
        for attempt in range(1, attempts + 1):
            if not self.slots.acquire(blocking=False):
                self._release_probe(name, probe)
                return self._failure(tool, 'worker_capacity', attempt - 1, started)
            cancellation = threading.Event()
            local = ToolContext(context.case_id, context.question, cancellation)
            try:
                future = self.pool.submit(copy_context().run, tool.execute, dict(arguments), local)
            except Exception:
                self.slots.release()
                self._release_probe(name, probe)
                return self._failure(tool, 'executor_closed', attempt - 1, started)
            future.add_done_callback(self._release)
            try:
                data = future.result(timeout=tool.timeout_seconds or self.policy.timeout_seconds)
                if type(data) is not dict:
                    raise ValueError('tool_result_must_be_object')
                if len(json.dumps(data, allow_nan=False).encode()) > self.policy.max_result_bytes:
                    raise ValueError('tool_result_too_large')
                status = data.get('status')
                if status == 'timeout':
                    self._record(name, False, probe)
                    code = data.get('error_code', 'timeout')
                    return ToolResult(name, 'timeout', data, code, attempt,
                                      (self.clock() - started) * 1000)
                if status in ('failed', 'error'):
                    code = data.get('error_code', status)
                    last_status = status
                    last_data = data
                    if status == 'failed' and tool.retry_safe and attempt < attempts:
                        continue
                    self._record(name, False, probe)
                    return ToolResult(name, status, data, code, attempt,
                                      (self.clock() - started) * 1000)
                if status == 'rejected':
                    self._record(name, True, probe)
                    return ToolResult(name, 'rejected', data, data.get('error_code', 'rejected'),
                                      attempt, (self.clock() - started) * 1000)
                self._record(name, True, probe)
                return ToolResult(name, 'completed', data, attempts=attempt,
                                  latency_ms=(self.clock() - started) * 1000)
            except FutureTimeout:
                cancellation.set()
                code = 'timeout'
                last_status = None
                last_data = None
                # An uncancellable invocation keeps its worker slot until it actually exits.
                break
            except (ValueError, KeyError, TypeError):
                code = 'invalid_tool_payload'
                last_status = None
                last_data = None
                break
            except Exception:
                code = 'execution_error'
                last_status = None
                last_data = None
        self._record(name, False, probe)
        if last_status is not None and last_data is not None:
            return ToolResult(name, last_status, last_data, code, attempt,
                              (self.clock() - started) * 1000)
        return self._failure(tool, code, attempt, started)

    def _release(self, future: Future[Any]) -> None:
        self.slots.release()

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> ToolExecutor:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
