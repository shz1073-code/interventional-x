"""Synthetic CPU fixtures: explicit frames, injected capabilities and disposable HDD state."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
from PIL import Image
import pytest

from ix.agent.observability_gate import ObservabilityGate
from ix.agent.orchestrator import Orchestrator
from ix.backends.fake import FakeBackend
from ix.config.schema import ServingProfile, ToolPolicy, load_profile
from ix.obs.runtime import ROOT
from ix.obs.tracer import Tracer
from ix.registry.case_registry import CaseRegistry
from ix.tools.adapters import CapabilityAdapters
from ix.tools.executor import ToolExecutor


@pytest.fixture
def cases(tmp_path: Path) -> CaseRegistry:
    registry = CaseRegistry((tmp_path,))
    for case_id, moving in (('case-a', True), ('case-b', False)):
        folder = tmp_path / case_id
        folder.mkdir()
        names = []
        for index in range(16):
            name = f'{index:03d}.png'
            Image.fromarray(np.full((24, 32), index * 5 if moving else 7,
                                    dtype='uint8')).save(folder / name)
            names.append(name)
        registry.register({'case_id': case_id, 'frame_root': str(folder), 'frames': names,
                           'fov_xyxy': [2, 2, 30, 22], 'metadata': {'frame_count': 16}})
    return registry


@pytest.fixture
def harness(tmp_path: Path, cases: CaseRegistry) -> Iterator[Callable[..., Any]]:
    executors = []

    def build(backend: FakeBackend | None = None, **kwargs: Any) -> Orchestrator:
        profile = load_profile(ROOT / 'configs/profiles/throughput_staging.json')
        profile = replace(profile, tools=ToolPolicy(retries=0, timeout_seconds=1))

        def observe(case: Any, window: Any) -> dict[str, Any]:
            return {'facts': [{'subject': 'guidewire', 'predicate': 'relative_position',
                               'value': 'changed', 'text': '导丝相对背景的位置发生变化。'}]}

        def retrieve(query: str, original: str) -> dict[str, Any]:
            return {'status': 'completed', 'outcome': 'hits', 'references': [
                {'text': '二维投影需要保留背景参照。', 'card_scope': 'general_principle'}]}

        adapters = CapabilityAdapters(cases, ObservabilityGate(), observe, retrieve)
        tools = ToolExecutor(adapters.tools(), profile.tools)
        executors.append(tools)
        return Orchestrator(backend or FakeBackend(), tools, cases, profile,
                            Tracer(tmp_path / 'spans.jsonl', 'test-git', 'profile-sha',
                                   'registry-sha'), **kwargs)

    yield build
    for executor in executors:
        executor.close()
