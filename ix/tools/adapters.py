"""Thin capability ports; observers/retrievers/scorers are injected, never auto-loaded."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
from PIL import Image

from ix.agent.intent import measurement_payload
from ix.agent.observability_gate import ObservabilityGate
from ix.registry.case_registry import CaseRegistry, CaseSpec
from ix.tools.base import ToolContext

Observer = Callable[[CaseSpec, tuple[int, int] | None], dict[str, Any]]
Retriever = Callable[[str, str], dict[str, Any]]
Locator = Callable[[dict[str, Any]], Any]


@dataclass
class CapabilityTool:
    name: str
    function: Callable[[dict[str, Any], ToolContext], dict[str, Any]]
    retry_safe: bool = True
    timeout_seconds: float | None = None
    description: str = ''
    argument_schema: dict[str, Any] | None = None

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        return self.function(arguments, context)

    def degrade(self, error_code: str) -> dict[str, Any] | None:
        return None


class CapabilityAdapters:
    def __init__(self, cases: CaseRegistry, gate: ObservabilityGate, observer: Observer,
                 retriever: Retriever, locator: Locator | None = None,
                 fast_scorer: Callable[[dict[str, Any]], Any] | None = None) -> None:
        self.cases = cases
        self.gate = gate
        self.observer = observer
        self.retriever = retriever
        self.locator = locator
        self.fast_scorer = fast_scorer

    def inspect(self, arguments: dict[str, Any], context: ToolContext,
                windowed: bool = False) -> dict[str, Any]:
        allowed = {'start', 'stop'} if windowed else set()
        if set(arguments) - allowed:
            raise ValueError('invalid_visual_arguments')
        window = None
        if windowed:
            if set(arguments) != allowed or any(type(x) is not int for x in arguments.values()):
                raise ValueError('integer_window_required')
            window = (arguments['start'], arguments['stop'])
        report = self.gate.check(self.cases.frames(context.case_id, window))
        envelope = {'case_id': context.case_id, 'window': window,
                    'observability': report.to_dict()}
        if report.status != 'observable':
            return {**envelope, 'status': report.status, 'facts': [],
                    'visual_model_called': False}
        if context.cancellation.is_set():
            raise TimeoutError('cancelled_before_observer')
        result = self.observer(self.cases.get(context.case_id), window)
        return {**result, **envelope, 'status': 'completed', 'visual_model_called': True}

    def retrieve(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        if set(arguments) - {'query'}:
            raise ValueError('invalid_retrieval_arguments')
        query = arguments.get('query', context.question)
        if type(query) is not str or not 1 <= len(query) <= 12000:
            raise ValueError('invalid_retrieval_query')
        result = self.retriever(query, context.question)
        if result.get('status') == 'completed' and 'facts' not in result:
            facts = []
            for reference in result.get('references') or []:
                text = next((reference[key] for key in
                             ('text', 'content', 'summary', 'snippet', 'paraphrase_zh')
                             if isinstance(reference.get(key), str)), '')
                if text:
                    facts.append({'subject': 'general_principle', 'predicate': 'reference',
                                  'value': text, 'text': text})
            result = {**result, 'facts': facts, 'card_scope': 'general_principle'}
        return result

    def locate(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        if arguments:
            raise ValueError('invalid_locator_arguments')
        case = self.cases.get(context.case_id)
        if self.locator is None:
            return {'status': 'unavailable', 'error_code': 'locator_not_injected'}
        with Image.open(case.frame_root / case.frames[0]) as image:
            original_wh = list(image.size)
        originals = case.metadata.get('source_frames') or [
            {'frame_index': index} for index in range(len(case.frames))]
        source_frames = [{'path': name, 'frame_index': originals[index]['frame_index'],
                          'sha256': case.frame_sha256[index]}
                         for index, name in enumerate(case.frames)]
        record = {**case.metadata, 'case_id': case.case_id, 'frame_root': str(case.frame_root),
                  'video_id': case.metadata.get('video_id', case.case_id),
                  'source_frames': source_frames, 'fixed_fov': {
                  'video_id': case.metadata.get('video_id', case.case_id),
                  'original_wh': original_wh, 'box_xyxy': list(case.fov_xyxy)}}
        result = self.locator(record)
        data = result[0] if isinstance(result, tuple) else result
        if self.fast_scorer is not None:
            data = {**data, 'fast_scores': self.fast_scorer(record)}
        return data

    def measure(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        # Lazy CPU-only import retains the existing AST/seccomp/PixelSpacing implementation.
        from ix.tools.measurement_sandbox import (
            native_arguments, run_measurement_sandbox, validate_task
        )

        evidence = measurement_payload(context.question)
        if evidence is None:
            return {'status': 'rejected', 'error_code': 'explicit_coordinates_required'}
        arguments = native_arguments(arguments)
        for key in ('points', 'times', 'pixel_spacing'):
            if key in arguments and arguments[key] != evidence.get(key):
                return {'status': 'rejected', 'error_code': 'measurement_evidence_mismatch'}
            if key in evidence:
                arguments[key] = evidence[key]
        validate_task(arguments, context.question)
        result = run_measurement_sandbox(arguments, evidence=evidence)
        if result.get('status') == 'completed':
            text = f"投影位移：{result['result']} {result['unit']}。"
        elif result.get('status') == 'missing_calibration':
            text = '未提供 PixelSpacing，不能把像素位移换算为毫米。'
        else:
            return result
        return {**result, 'facts': [{'subject': 'projected_measurement',
                'predicate': 'displacement' if result['status'] == 'completed' else 'calibration',
                'value': str(result.get('result', 'missing_calibration')), 'text': text}]}

    def tools(self) -> list[CapabilityTool]:
        tools = [CapabilityTool('inspect_video', self.inspect),
                CapabilityTool('inspect_video_window',
                               lambda args, ctx: self.inspect(args, ctx, True)),
                CapabilityTool('locate_motion_candidates', self.locate),
                CapabilityTool('retrieve_medical_knowledge', self.retrieve),
                CapabilityTool('run_measurement_sandbox', self.measure, timeout_seconds=5)]
        specifications = {
            'inspect_video': ('Observe the registered sequence after the physical FOV gate.', {}),
            'inspect_video_window': ('Observe a consecutive window. start/stop are zero-based '
                 'inclusive positions in the registered frame list.',
                 {'start': {'type': 'integer'}, 'stop': {'type': 'integer'}}),
            'locate_motion_candidates': ('Find temporal proposals through an injected locator. '
                                         'Candidates are not confirmed instrument motion.', {}),
            'retrieve_medical_knowledge': ('Retrieve general principles using the original '
                                           'question for the intent guard.',
                                           {'query': {'type': 'string'}}),
            'run_measurement_sandbox': ('Run restricted NumPy displacement/speed code. '
                 'Coordinates and calibration are bound to explicit request evidence. '
                 'code must assign result once. No imports, print, loops, or reassignment of '
                 'points/times/np. The sandbox already provides np, points, times. '
                 'Allowed NumPy calls: sqrt,sum,diff,abs,mean,min,max,square,cumsum. '
                 'For Euclidean segment displacement use '
                 'result=np.sqrt(np.sum(np.diff(points,axis=0)**2,axis=1)). '
                 'For speed divide that expression by np.diff(times). '
                 'unit must match the requested pixel or mm. Do not scale in code: '
                 'the worker applies PixelSpacing once, or returns missing_calibration. '
                 'Coordinates, times and calibration are server-bound evidence, not callable '
                 'arguments. The worker receives them from the explicit request payload.',
                 {'code': {'type': 'string'}, 'unit': {'type': 'string', 'enum': ['pixel', 'mm']},
                  'quantity': {'type': 'string', 'enum': ['displacement', 'speed']}})}
        for tool in tools:
            description, properties = specifications[tool.name]
            required = ['start', 'stop'] if tool.name == 'inspect_video_window' else \
                ['code', 'unit'] if tool.name == 'run_measurement_sandbox' else []
            tool.description = description
            tool.argument_schema = {'type': 'object', 'properties': properties,
                                    'required': required, 'additionalProperties': False}
        return tools
