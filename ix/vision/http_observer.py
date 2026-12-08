"""Digest-bound fixed-FOV observations through the injected verified HTTP backend."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from ix.backends.base import GenerationRequest, ModelBackend
from ix.data.cathaction import sample_indices
from ix.obs.runtime import sha256
from ix.registry.case_registry import CaseSpec

MOTIONS = ['advance', 'retract', 'rotate', 'stationary', 'shape_or_position_change',
           'no_temporal_evidence', 'unreported', 'uncertain']
ENTITY = {'type': 'object', 'required': ['visible', 'motion', 'relative_reference',
          'frame_span', 'evidence_note'], 'additionalProperties': False, 'properties': {
          'visible': {'type': 'string', 'maxLength': 32},
          'motion': {'type': 'string', 'enum': MOTIONS},
          'relative_reference': {'type': 'string', 'maxLength': 96},
          'frame_span': {'type': 'array', 'maxItems': 2, 'items': {'type': 'array',
                         'maxItems': 2, 'items': {'type': 'integer'}}},
          'evidence_note': {'type': 'array', 'maxItems': 2,
                            'items': {'type': 'string', 'maxLength': 128}}}}
OBSERVATION_SCHEMA = {'type': 'object', 'required': ['catheter', 'guidewire',
                     'uncertainty_flags'], 'additionalProperties': False, 'properties': {
                     'catheter': ENTITY, 'guidewire': ENTITY, 'uncertainty_flags': {
                     'type': 'array', 'maxItems': 2, 'items': {'type': 'object',
                     'required': ['frame_span', 'text'],
                     'additionalProperties': False, 'properties': {
                     'frame_span': {'type': 'array', 'items': {'type': 'integer'}},
                     'text': {'type': 'string', 'maxLength': 128}}}}}}


def observation_prompt(start: int, stop: int) -> str:
    return (f'根据有序透视图像输出实体事实JSON。区间绝对帧{start}至{stop}。'
            '键catheter、guidewire、uncertainty_flags。每个实体含visible、motion、'
            'relative_reference、frame_span、evidence_note；motion只能为' +
            ','.join(sorted(MOTIONS)) + '。区分主体与参照物，不从屏幕左右直接推断体内推进。'
            '不能确认则标uncertain，未报告主体标unreported。')


def absolute_indices(case: CaseSpec) -> list[int]:
    source = case.metadata.get('source_frames')
    if source:
        return [row['frame_index'] for row in source]
    clip = case.metadata.get('source_clip')
    if clip:
        return sample_indices(clip['start'], clip['stop'], len(case.frames))
    return list(range(len(case.frames)))


def observation_request(case: CaseSpec, directory: Path, adapter_id: str,
                        window: tuple[int, int] | None = None) -> GenerationRequest:
    start, stop = window or (0, len(case.frames) - 1)
    if not 0 <= start <= stop < len(case.frames):
        raise ValueError('window_out_of_case_bounds')
    absolute = absolute_indices(case)
    content: list[dict[str, Any]] = [{'type': 'text',
                     'text': observation_prompt(absolute[start], absolute[stop])}]
    folder = directory / sha256_bytes(case.case_id + f':{start}:{stop}')
    folder.mkdir(parents=True, exist_ok=True)
    for number, index in enumerate(sample_indices(start, stop, 16)):
        source = case.frame_root / case.frames[index]
        if sha256(source) != case.frame_sha256[index]:
            raise ValueError('registered_frame_content_changed')
        path = folder / f'{number:02d}.png'
        with Image.open(source) as image:
            image.convert('L').crop(case.fov_xyxy).save(path)
        content.extend([{'type': 'text', 'text': f'相对帧 {absolute[index] - absolute[start]}：'},
                        {'type': 'image', 'path': str(path.resolve()), 'sha256': sha256(path)}])
    return GenerationRequest(({'role': 'user', 'content': content},), 'observe', 1200, adapter_id)


class HTTPObserver:
    def __init__(self, backend: ModelBackend, image_directory: Path, adapter_id: str) -> None:
        self.backend = backend
        self.directory = image_directory
        self.adapter_id = adapter_id

    def __call__(self, case: CaseSpec, window: tuple[int, int] | None) -> dict[str, Any]:
        request = observation_request(case, self.directory, self.adapter_id, window)
        generation = self.backend.generate_structured(request, OBSERVATION_SCHEMA)
        parsed = generation.structured
        if parsed is None:
            raise ValueError('observation_schema_missing')
        facts = []
        for entity in ('catheter', 'guidewire'):
            value = parsed[entity]
            text = f"{entity}：{value['motion']}；参照：{value['relative_reference']}。"
            text += ' '.join(value['evidence_note'])
            facts.append({'subject': entity, 'predicate': 'motion',
                          'value': value['motion'], 'text': text})
        return {'facts': facts, 'entity_slots': parsed, 'generation': {
                'ttft_ms': generation.ttft_ms, 'tpot_ms': generation.tpot_ms,
                'prompt_tokens': generation.prompt_tokens,
                'completion_tokens': generation.completion_tokens}}


def sha256_bytes(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode()).hexdigest()[:24]
