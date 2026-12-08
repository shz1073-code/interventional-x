"""Registry, routing, backend, circuit and grounding boundaries on CPU only."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np
import pytest

from ix.agent.guards import ANSWER_SCHEMA, ClaimVerifier, ComplianceGate, GuardDecision
from ix.agent.intent import classify
from ix.agent.observability_gate import ObservabilityGate
from ix.agent.orchestrator import STAGES, TurnRequest
from ix.backends.adapters import HFBackendAdapter, TokenChunk
from ix.backends.base import GenerationRequest
from ix.backends.fake import FakeBackend
from ix.config.schema import ServingProfile, ToolPolicy, load_profile, strict_construct
from ix.config.validation import parse_structured
from ix.obs.runtime import ROOT, atomic_json, sha256
from ix.registry.case_registry import CaseRegistry
from ix.registry.model_registry import ModelRegistry, UnsafeArtifactError
from ix.tools.adapters import CapabilityAdapters, CapabilityTool
from ix.tools.base import ToolContext
from ix.tools.executor import ToolExecutor


def registry_fixture(tmp_path: Path) -> Path:
    models = {}
    for name, status in (('safe', 'approved_candidate'),
                         ('unsafe', 'deprecated_unsafe_static_hallucination')):
        directory = tmp_path / name
        directory.mkdir()
        weight = directory / 'adapter.safetensors'
        weight.write_text(name)
        models[name] = {'artifact_id': name, 'kind': 'description_adapter',
                        'path': str(directory), 'files': {weight.name: sha256(weight)},
                        'status': status, 'evaluation': {}}
    path = tmp_path / 'registry.json'
    atomic_json(path, {'default_adapter': 'safe', 'models': models})
    return path


def test_profiles_are_strict_and_deterministic() -> None:
    profile = load_profile(ROOT / 'configs/profiles/deterministic_eval.json')
    assert profile.serving.max_num_seqs == 1 and profile.serving.temperature == 0
    throughput = load_profile(ROOT / 'configs/profiles/throughput_staging.json')
    assert throughput.serving.max_num_seqs == 4 and throughput.serving.enable_prefix_caching
    for data in ({'max_num_seqs': True}, {'temperature': float('inf')}, {'unexpected': 1}):
        with pytest.raises(ValueError):
            strict_construct(ServingProfile, data)


def test_registry_forbids_unsafe_default_and_checksum_changes(tmp_path: Path) -> None:
    path = registry_fixture(tmp_path)
    registry = ModelRegistry(path)
    assert registry.audit()['checksums_verified']
    with pytest.raises(UnsafeArtifactError):
        registry.resolve('unsafe', production_default=True)
    document = json.loads(path.read_text())
    document['default_adapter'] = 'unsafe'
    atomic_json(path, document)
    with pytest.raises(UnsafeArtifactError):
        ModelRegistry(path)
    (tmp_path / 'safe/adapter.safetensors').write_text('tampered')
    with pytest.raises(ValueError, match='checksum'):
        registry.resolve('safe')


def test_registry_prevents_aliasing_unsafe_weights(tmp_path: Path) -> None:
    path = registry_fixture(tmp_path)
    value = json.loads(path.read_text())
    value['models']['alias'] = {**value['models']['unsafe'], 'artifact_id': 'alias',
                                'status': 'approved_candidate'}
    atomic_json(path, value)
    with pytest.raises(UnsafeArtifactError):
        ModelRegistry(path).resolve('alias', production_default=True)


def test_case_paths_and_fixed_fov_are_bound(cases: CaseRegistry, tmp_path: Path) -> None:
    record = {'case_id': 'escape', 'frame_root': str(tmp_path / 'case-a'),
              'frames': ['../../outside.png'], 'fov_xyxy': [0, 0, 1, 1]}
    with pytest.raises((ValueError, FileNotFoundError)):
        cases.register(record)
    assert len(cases.frames('case-a')) == 16
    with pytest.raises(ValueError):
        cases.frames('case-a', (2, 90))


@pytest.mark.parametrize('intensity,bucket', [(0, 'exact_frozen'), (1, 'observable')])
def test_observability_gate_uses_all_frame_pairs(intensity: int, bucket: str) -> None:
    frames = [np.zeros((16, 16), dtype='uint8') for _ in range(16)]
    frames[7][:] = intensity
    report = ObservabilityGate().check(frames)
    assert report.bucket == bucket and report.pairs_checked == 120
    assert report.end_mad == 0


def test_near_frozen_blocks_before_observer(cases: CaseRegistry) -> None:
    called = []
    adapters = CapabilityAdapters(cases, ObservabilityGate(),
                                  lambda *args: called.append(args) or {}, lambda *args: {})
    result = adapters.inspect({}, ToolContext('case-b', 'motion question'))
    assert result['status'] == 'insufficient_temporal_evidence'
    assert not called and not result['visual_model_called']
    with pytest.raises(ValueError):
        adapters.inspect({'case_id': 'case-a'}, ToolContext('case-b', 'q'))
    frames = [np.zeros((100, 100), dtype='uint8') for _ in range(16)]
    frames[2][0, 0] = 20
    assert ObservabilityGate().check(frames).bucket == 'near_frozen'


def test_intent_uses_backend_for_domain_questions_without_rules() -> None:
    backend = FakeBackend()
    question = 'Explain an unfamiliar specialist concept.'
    assert classify(backend, question).source == 'structured_backend'
    assert len(backend.requests) == 1
    assert classify(backend, 'MEASURE_JSON={"points":[[0,0],[1,1]]}').source.startswith('explicit')
    assert classify(backend, 'anything', ['fps']).query_type == 'metadata_only'
    assert len(backend.requests) == 1


@pytest.mark.parametrize('response', ['invalid JSON', {'query_type': 'visual_only',
                         'need_video': False, 'need_knowledge': False, 'need_metadata': False}])
def test_intent_failure_falls_back_to_hybrid(response: Any) -> None:
    result = classify(FakeBackend({'intent': [response]}), 'ordinary question')
    assert result.query_type == 'hybrid' and result.source == 'conservative_intent'


def test_backend_timing_uses_driver_chunks_without_model_patch() -> None:
    class Driver:
        def stream(self, request: GenerationRequest) -> Any:
            yield TokenChunk('{', prompt_tokens=10, cached_tokens=3)
            yield TokenChunk('}')

        def health(self) -> dict[str, Any]:
            return {'ready': True}

        def close(self) -> None:
            return None

    backend = HFBackendAdapter(Driver())
    result = backend.generate_structured(GenerationRequest((), 'answer'), {'type': 'object'})
    assert result.structured == {} and result.completion_tokens == 2
    assert result.ttft_ms is not None and result.tpot_ms is not None
    assert result.prompt_tokens == 10 and result.cached_tokens == 3


def test_tool_retries_and_distinguishes_empty_result() -> None:
    calls = []

    def execute(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError('transient')
        return {'references': [], 'status': 'completed', 'outcome': 'empty'}

    executor = ToolExecutor([CapabilityTool('search', execute)], ToolPolicy())
    try:
        result = executor.execute('search', {}, ToolContext('case-a', 'q'))
        assert result.status == 'completed' and result.attempts == 2
        assert result.data['references'] == [] and result.error_code is None
    finally:
        executor.close()


def test_timeout_keeps_worker_bound_and_preserves_cause() -> None:
    release = threading.Event()
    tool = CapabilityTool('slow', lambda *args: release.wait(0.2) or {})
    tool.degrade = lambda code: {'fallback': 'recorded', 'cause': code}
    executor = ToolExecutor([tool], ToolPolicy(timeout_seconds=0.01, max_workers=1))
    try:
        result = executor.execute('slow', {}, ToolContext('case-a', 'q'))
        assert result.status == 'degraded' and result.degraded_from == 'timeout'
        busy = executor.execute('slow', {}, ToolContext('case-a', 'q'))
        assert busy.error_code == 'worker_capacity'
    finally:
        release.set()
        executor.close()


def test_sliding_breaker_half_open_and_nested_failure() -> None:
    clock = [0.0]
    fail = [True]
    def operation(*args: Any) -> dict[str, Any]:
        return {'status': 'timeout', 'error_code': 'upstream_timeout'} if fail[0] \
            else {'status': 'completed'}

    tool = CapabilityTool('tool', operation)
    executor = ToolExecutor([tool], ToolPolicy(retries=0, breaker_failures=2,
                            breaker_cooldown_seconds=5), lambda: clock[0])
    try:
        first = executor.execute('tool', {}, ToolContext('case-a', 'q'))
        assert first.status == 'timeout' and first.error_code == 'upstream_timeout'
        fail[0] = False
        executor.execute('tool', {}, ToolContext('case-a', 'q'))
        fail[0] = True
        executor.execute('tool', {}, ToolContext('case-a', 'q'))
        assert executor.execute('tool', {}, ToolContext('case-a', 'q')).status == 'circuit_open'
        clock[0] = 6
        fail[0] = False
        assert executor.execute('tool', {}, ToolContext('case-a', 'q')).status == 'completed'
        assert executor.circuits['tool'].open_until == 0
    finally:
        executor.close()


def test_orchestrator_eight_stages_correction_trace_and_frozen_knowledge(harness: Callable) -> None:
    backend = FakeBackend({'answer': ['{"answer":1}']})
    engine = harness(backend)
    result = engine.run(TurnRequest('s', 'case-a', 't1', 'explain'))
    assert result['stages'] == list(STAGES)
    assert len(result['schema_errors']) == 1
    repair = next(request for request in backend.requests if request.purpose == 'repair')
    assert 'schema_errors' in repair.messages[-1]['content']
    parse_structured(result['answer'], ANSWER_SCHEMA)
    rows = [json.loads(line) for line in engine.tracer.path.read_text().splitlines()]
    root = next(row for row in rows if row['stage'] == 'turn')
    assert {'git_sha', 'profile_sha256', 'registry_sha256'} <= root['attributes'].keys()
    assert all(row['trace_id'] == root['trace_id'] for row in rows)
    assert all(row['parent_span_id'] for row in rows if row['stage'] != 'turn')
    assert any(row['stage'] == 'backend.intent' for row in rows)
    result = engine.run(TurnRequest('s2', 'case-b', 't2', 'explain'))
    assert '导丝相对背景' not in result['answer']['answer']
    assert '二维投影' in result['answer']['answer']
    assert '采样画面' in result['answer']['limitation']


def test_double_schema_failure_is_deterministic_fallback(harness: Callable) -> None:
    engine = harness(FakeBackend({'answer': ['broken'], 'repair': ['still broken']}))
    result = engine.run(TurnRequest('s', 'case-a', 't', 'explain'))
    assert len(result['schema_errors']) == 2
    assert result['answer']['claims']
    parse_structured(result['answer'], ANSWER_SCHEMA)


def test_repeated_tool_rejection_stops_and_case_history_is_bounded(harness: Callable) -> None:
    plan = {'calls': [{'name': 'inspect_video', 'arguments': {}}], 'done': False}
    engine = harness(FakeBackend({'plan': [plan, plan]}))
    result = engine.run(TurnRequest('s', 'case-a', 't', 'q'))
    assert len(result['tools']) == 1 and result['tool_stop_code'] == 'REPEATED_CALL_STOP'
    with pytest.raises(ValueError, match='history_case'):
        engine.run(TurnRequest('s', 'case-a', 't2', 'q', history=[{'case_id': 'case-b'}]))
    engine.profile = replace(engine.profile, context_max_chars=100)
    result = engine.run(TurnRequest('s', 'case-a', 't3', 'q',
                        history=[{'case_id': 'case-a', 'answer': 'x' * 200}]))
    assert result['history'] == []


def test_guards_local_repair_fallback_and_refusal() -> None:
    fact = {'fact_id': 'e1', 'subject': 'catheter', 'predicate': 'motion',
            'value': 'stationary', 'text': '导管相对背景不动。'}
    answer = {'answer': 'incorrect', 'explanation': '', 'next_considerations': '',
              'limitation': '', 'claims': [{**fact, 'subject': 'guidewire'}]}
    fixed, decision = ClaimVerifier().check(answer, [fact], [])
    assert decision.action == 'local_repair' and fixed['claims'][0]['subject'] == 'catheter'
    answer['claims'] = []
    assert ClaimVerifier().check(answer, [], [])[1].action == 'fact_fallback'
    from ix.tools.base import ToolResult

    assert ComplianceGate().check(answer, [], [ToolResult('x', 'completed',
                                  {'requires_refusal': True})])[1].action == 'refuse'
    assert GuardDecision('pass').action == 'pass'


def test_measurement_adapter_retains_calibration_and_ast_guards(cases: CaseRegistry) -> None:
    adapters = CapabilityAdapters(cases, ObservabilityGate(), lambda *args: {}, lambda *args: {})
    question = '单位mm MEASURE_JSON={"points":[[0,0],[3,4]]}'
    args = {'code': 'result=np.sqrt(np.sum(np.diff(points,axis=0)**2,axis=1))',
            'points': [[0, 0], [3, 4]], 'unit': 'mm'}
    result = adapters.measure(args, ToolContext('case-a', question))
    assert result['status'] == 'missing_calibration' and not result['executed']
    args['unit'] = 'pixel'
    result = adapters.measure(args, ToolContext('case-a', 'MEASURE_JSON={"points":[[0,0],[3,4]]}'))
    assert result['result'] == [5.0] and result['network'] == 'seccomp_denied'
    bound = {key: value for key, value in args.items() if key != 'points'}
    result = adapters.measure(bound, ToolContext('case-a',
                              'MEASURE_JSON={"points":[[0,0],[3,4]]}'))
    assert result['result'] == [5.0]
    args['points'] = [[0, 0], [9, 9]]
    result = adapters.measure(args, ToolContext('case-a',
                              'MEASURE_JSON={"points":[[0,0],[3,4]]}'))
    assert result['error_code'] == 'measurement_evidence_mismatch'


def test_existing_cpu_locator_and_injected_fast_scorer(cases: CaseRegistry) -> None:
    calls = []

    def locate(record: dict[str, Any]) -> dict[str, Any]:
        calls.append(record['case_id'])
        frames = record['source_frames']
        return {'status': 'completed', 'candidate_windows': [{'start': 0, 'stop': len(frames) - 1}]}

    adapters = CapabilityAdapters(cases, ObservabilityGate(), lambda *args: {}, lambda *args: {},
                                  locate, lambda record: {'class_scores': [0.1] * 6})
    result = adapters.locate({}, ToolContext('case-a', 'q'))
    assert calls == ['case-a'] and len(result['fast_scores']['class_scores']) == 6
    assert result['status'] == 'completed'


def test_registered_pixels_are_immutable(cases: CaseRegistry) -> None:
    from PIL import Image

    spec = cases.get('case-a')
    spec.metadata['frame_count'] = 999
    assert cases.get('case-a').metadata['frame_count'] == 16
    Image.new('L', (32, 24), 42).save(spec.frame_root / spec.frames[0])
    with pytest.raises(ValueError, match='content_changed'):
        cases.frames('case-a')


def test_inflight_success_does_not_prematurely_close_open_circuit() -> None:
    from concurrent.futures import ThreadPoolExecutor

    entered = threading.Event()
    release = threading.Event()

    def function(arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        if arguments.get('slow'):
            entered.set()
            release.wait(2)
            return {'status': 'completed'}
        return {'status': 'error'}

    executor = ToolExecutor([CapabilityTool('service', function)], ToolPolicy(
        retries=0, max_workers=3, timeout_seconds=3, breaker_failures=2))
    try:
        with ThreadPoolExecutor(max_workers=1) as callers:
            pending = callers.submit(executor.execute, 'service', {'slow': True},
                                     ToolContext('case-a', 'q'))
            assert entered.wait(1)
            for _ in range(2):
                assert executor.execute('service', {}, ToolContext('case-a', 'q')).status == 'error'
            release.set()
            assert pending.result(1).status == 'completed'
            blocked = executor.execute('service', {}, ToolContext('case-a', 'q'))
            assert blocked.status == 'circuit_open'
    finally:
        release.set()
        executor.close()
