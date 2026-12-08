"""CPU regressions for adapter isolation and generic evidence completion contracts."""
from __future__ import annotations

import json
import ast
from pathlib import Path
from typing import Any, Callable

import pytest

from ix.agent.orchestrator import TurnRequest
from ix.backends.adapters import HTTPBackendConfig, HTTPVLLMBackendClient
from ix.backends.base import GenerationRequest
from ix.backends.fake import FakeBackend
from ix.backends.traced import TracedBackend
from ix.obs.tracer import Tracer
from ix.obs.runtime import ROOT
from ix.registry.case_registry import CaseRegistry
from ix.serve.vllm_worker import select_model
from ix.tools.adapters import CapabilityAdapters
from ix.tools.executor import ToolExecutor
from ix.tools.adapters import CapabilityTool
from ix.tools.base import ToolContext
from ix.config.schema import ToolPolicy
from ix.agent.observability_gate import ObservabilityGate
from ix.vision.http_observer import HTTPObserver, observation_prompt

EMPTY = {'calls': [], 'done': True}
VISUAL_INTENT = {'query_type': 'visual_only', 'need_video': True,
                 'need_knowledge': False, 'need_metadata': False}


def test_single_task_adapter_requires_images() -> None:
    kinds = {'D1_v2': 'description_adapter', 'D4_mdpo': 'description_adapter'}
    assert select_model(None, 0, kinds) == 'qwen35_4b_base'
    assert select_model('qwen35_4b_base', 0, kinds) == 'qwen35_4b_base'
    assert select_model('D1_v2', 1, kinds) == 'D1_v2'
    for name in kinds:
        with pytest.raises(ValueError, match='visual_adapter_requires_images'):
            select_model(name, 0, kinds)
    with pytest.raises(ValueError, match='unknown_or_unsafe'):
        select_model('unregistered', 1, kinds)


def test_premature_done_gets_one_repair_then_physical_gate(harness: Callable) -> None:
    call = {'calls': [{'name': 'inspect_video', 'arguments': {}}], 'done': False}
    backend = FakeBackend({'intent': [VISUAL_INTENT], 'plan': [EMPTY, call, EMPTY]})
    engine = harness(backend)
    state = engine.run(TurnRequest('s', 'case-b', 't', 'check sequence'))
    assert len(state['tools']) == 1
    data = state['tools'][0]['data']
    assert data['observability']['status'] == 'insufficient_temporal_evidence'
    assert data['visual_model_called'] is False
    plans = [request for request in backend.requests if request.purpose == 'plan']
    assert len(plans) == 3 and plans[1].context['missing_required_modalities'] == ['visual']
    assert plans[1].context['completion_repair'] is True
    assert state['required_modalities'] == ['visual']
    assert state['tool_stop_code'] == 'EVIDENCE_COMPLETE'
    rows = [json.loads(line) for line in engine.tracer.path.read_text().splitlines()]
    span = next(row for row in rows if row['stage'] == 'tool_loop')
    trace = span['attributes']['planning_trace']
    assert len(trace) == 3 and trace[0]['stop_code'] == 'REPLAN_MISSING_MODALITIES'
    assert trace[-1]['missing_required_modalities'] == []


def test_second_empty_plan_fails_explicitly(harness: Callable) -> None:
    backend = FakeBackend({'intent': [VISUAL_INTENT], 'plan': [EMPTY, EMPTY]})
    state = harness(backend).run(TurnRequest('s', 'case-a', 't', 'check sequence'))
    assert state['tool_stop_code'] == 'MISSING_REQUIRED_MODALITIES'
    assert state['missing_required_modalities'] == ['visual']
    assert len([request for request in backend.requests if request.purpose == 'plan']) == 2
    assert state['planning_trace'][-1]['stop_code'] == 'MISSING_REQUIRED_MODALITIES'


def test_measurement_requires_measurement_not_visual(harness: Callable) -> None:
    backend = FakeBackend({'plan': [EMPTY, EMPTY]})
    state = harness(backend).run(TurnRequest('s', 'case-a', 't',
                    'MEASURE_JSON={"points":[[0,0],[3,4]]}'))
    assert state['required_modalities'] == ['measurement']
    assert state['missing_required_modalities'] == ['measurement']


def test_hybrid_requires_both_tools_and_invalid_arguments_do_not_satisfy(harness: Callable) -> None:
    calls = {'done': False, 'calls': [{'name': 'inspect_video', 'arguments': {'bad': 1}},
                                     {'name': 'retrieve_medical_knowledge', 'arguments': {}}]}
    backend = FakeBackend({'plan': [calls, EMPTY, EMPTY]})
    state = harness(backend).run(TurnRequest('s', 'case-a', 't', 'question'))
    assert state['required_modalities'] == ['knowledge', 'visual']
    assert state['missing_required_modalities'] == ['visual']
    assert state['tool_stop_code'] == 'MISSING_REQUIRED_MODALITIES'


class RoutingHTTPClient(HTTPVLLMBackendClient):
    def __init__(self) -> None:
        super().__init__(HTTPBackendConfig('http://127.0.0.1:1', 'qwen35_4b_base'))
        self.bodies: list[dict[str, Any]] = []

    def _request(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        assert body is not None
        self.bodies.append(body)
        purpose = body['response_format']['json_schema']['name']
        user = body['messages'][-1]['content']
        if purpose == 'observe':
            value = {entity: {'visible': 'reported', 'motion': 'stationary',
                'relative_reference': 'background', 'frame_span': [[100, 130]],
                'evidence_note': ['position unchanged']} for entity in ('catheter', 'guidewire')}
            value['uncertainty_flags'] = []
        elif purpose == 'intent':
            value = VISUAL_INTENT
        elif purpose == 'plan':
            context = json.loads(user)
            value = EMPTY if context['used_tools'] else {'done': False, 'calls': [
                {'name': 'inspect_video', 'arguments': {}}]}
        else:
            context = json.loads(user)
            value = FakeBackend().generate(GenerationRequest((), 'answer',
                                context={'facts': context['facts']})).structured
        return {'text': json.dumps(value), 'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}


def test_planning_schema_binds_arguments_to_each_tool(harness: Callable) -> None:
    class SchemaBackend(FakeBackend):
        def generate_structured(self, request: GenerationRequest,
                                schema: dict[str, Any]) -> Any:
            if request.purpose == 'plan':
                variants = schema['properties']['calls']['items']['oneOf']
                measure = next(row for row in variants if row['properties']['name']['enum'] ==
                               ['run_measurement_sandbox'])
                assert set(measure['properties']['arguments']['required']) == {'code', 'unit'}
                assert measure['properties']['arguments']['additionalProperties'] is False
                assert not {'points', 'times', 'pixel_spacing'} & set(
                    measure['properties']['arguments']['properties'])
            return super().generate_structured(request, schema)

    harness(SchemaBackend()).run(TurnRequest('s', 'case-a', 't', 'question'))


def test_measurement_coordinates_are_bound_without_optional_array_hallucination(
        cases: CaseRegistry) -> None:
    caps = CapabilityAdapters(cases, ObservabilityGate(), lambda *args: {}, lambda *args: {})
    executor = ToolExecutor(caps.tools(), ToolPolicy())
    args = {'code': 'result=np.sqrt(np.sum(np.diff(points,axis=0)**2,axis=1))', 'unit': 'mm'}
    try:
        question = 'MEASURE_JSON={"points":[[0,0],[3,4]],"pixel_spacing":[0.2,0.2]}'
        result = executor.execute('run_measurement_sandbox', args, ToolContext('case-a', question))
        assert result.status == 'completed' and result.data['result'] == [1.0]
        result = executor.execute('run_measurement_sandbox', args, ToolContext('case-a',
                                   'MEASURE_JSON={"points":[[0,0],[3,4]]}'))
        assert result.data['status'] == 'missing_calibration' and not result.data['executed']
    finally:
        executor.close()


def test_policy_rejection_preserves_its_cause() -> None:
    rejection = {'status': 'rejected', 'error_code': 'evidence_mismatch'}
    tool = CapabilityTool('x', lambda *args: rejection)
    executor = ToolExecutor([tool], ToolPolicy())
    try:
        result = executor.execute('x', {}, ToolContext('case-a', 'q'))
        assert result.status == 'rejected' and result.error_code == 'evidence_mismatch'
    finally:
        executor.close()


def test_control_base_observation_adapter_and_trace_parent(harness: Callable,
                                                        cases: CaseRegistry,
                                                        tmp_path: Path) -> None:
    client = RoutingHTTPClient()
    engine = harness(client)
    observer = HTTPObserver(TracedBackend(client, engine.tracer), tmp_path / 'views', 'D1_v2')
    caps = CapabilityAdapters(cases, ObservabilityGate(), observer, lambda *args: {})
    executor = ToolExecutor(caps.tools(), engine.profile.tools)
    engine.tools = executor
    try:
        result = engine.run(TurnRequest('s', 'case-a', 't', 'describe'))
        assert result['facts']
        for body in client.bodies:
            purpose = body['response_format']['json_schema']['name']
            assert body['model'] == ('D1_v2' if purpose == 'observe' else 'qwen35_4b_base')
        spans = [json.loads(line) for line in engine.tracer.path.read_text().splitlines()]
        root = next(row for row in spans if row['stage'] == 'turn')
        observed = next(row for row in spans if row['stage'] == 'backend.observe')
        assert observed['trace_id'] == root['trace_id'] and observed['parent_span_id']
        assert observed['attributes']['adapter_id'] == 'D1_v2'
        for row in spans:
            if row['stage'] in ('backend.intent', 'backend.plan', 'backend.answer'):
                assert row['attributes']['adapter_id'] == 'qwen35_4b_base'
    finally:
        executor.close()


def test_observer_prompt_matches_training_and_absolute_frame_offsets() -> None:
    text = observation_prompt(100, 226)
    assert text.startswith('根据有序透视图像输出实体事实JSON。区间绝对帧100至226。')
    from ix.vision.http_observer import MOTIONS

    assert '；motion只能为' + ','.join(sorted(MOTIONS)) + '。' in text
    assert '区分主体与参照物' in text and '未报告主体标unreported' in text
