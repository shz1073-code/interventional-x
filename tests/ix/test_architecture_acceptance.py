"""Source constraints, composition guards, and context budget bounds on CPU."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable

import pytest

from ix.agent.context import bounded_context
from ix.agent.intent import classify
from ix.audit.p03a_checks import check
from ix.backends.fake import FakeBackend
from ix.config.schema import load_profile
from ix.obs.runtime import ROOT, atomic_json, read_json
from ix.registry.case_registry import CaseRegistry
from ix.registry.model_registry import UnsafeArtifactError
from ix.serve.composition import create_application
from test_production_contracts import registry_fixture


def test_all_ix_sources_have_no_case_or_golden_routing_leakage() -> None:
    assert check()['passed']


def test_composition_enforces_registry_before_observer_factory(cases: CaseRegistry,
                                                              tmp_path: Path) -> None:
    directory = tmp_path / 'registry'
    directory.mkdir()
    registry_path = registry_fixture(directory)
    document = read_json(registry_path)
    document['models']['base'] = {**document['models']['safe'], 'artifact_id': 'base',
                                  'kind': 'base', 'status': 'base_verified'}
    atomic_json(registry_path, document)
    profile = replace(load_profile(ROOT / 'configs/profiles/deterministic_eval.json'),
                      model_id='base', adapter_id='safe')
    profile_path = tmp_path / 'profile.json'
    atomic_json(profile_path, asdict(profile))
    called = []

    def factory(spec: Any) -> Callable[..., Any]:
        called.append(spec.artifact_id)
        return lambda *args: {'facts': []}

    app = create_application(profile_path, registry_path, cases, FakeBackend(), factory,
                             lambda *args: {}, tmp_path / 'state', 'test-sha')
    assert called == ['safe']
    app.close()
    app.orchestrator.tools.close()
    atomic_json(profile_path, asdict(replace(profile, adapter_id='unsafe')))
    with pytest.raises(UnsafeArtifactError):
        create_application(profile_path, registry_path, cases, FakeBackend(), factory,
                           lambda *args: {}, tmp_path / 'unsafe-state', 'test-sha')
    assert called == ['safe']


@pytest.mark.parametrize('question', read_json(ROOT / 'configs/p03a_source_constraints.json')
                         ['denied_intent_vocabulary'])
def test_previous_golden_words_do_not_override_backend(question: str) -> None:
    backend = FakeBackend({'intent': [{'query_type': 'visual_only', 'need_video': True,
                          'need_knowledge': False, 'need_metadata': False}]})
    decision = classify(backend, question)
    assert decision.query_type == 'visual_only' and len(backend.requests) == 1


def test_context_budget_bounds_large_facts_without_recursive_history() -> None:
    facts = [{'text': 'x' * 1000, 'fact_id': f'e{index}'} for index in range(30)]
    history = [{'case_id': 'case-a', 'answer': 'y' * 4000} for _ in range(4)]
    selected, kept, audit = bounded_context('question', history, facts, 12000)
    assert audit['context_chars'] + audit['reserved_chars'] <= 12000
    assert len(kept) < 30 and len(selected) < 4
