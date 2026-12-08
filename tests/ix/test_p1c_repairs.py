"""General answer quality, support boundaries, retrieval identity and failed-route telemetry."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from ix.agent.guards import ANSWER_SCHEMA, GroundedSlotGuard, affirmative_motion
from ix.agent.orchestrator import TurnRequest
from ix.backends.base import GenerationRequest
from ix.backends.fake import FakeBackend
from ix.backends.traced import TracedBackend
from ix.config.validation import parse_structured
from ix.obs.tracer import Tracer
from ix.tools.base import ToolResult
from ix.tools.external_doc_retrieval import reference_facts


def answer(text: str, facts: list[dict[str, str]] | None = None) -> dict[str, Any]:
    claims = [{key: fact[key] for key in ('fact_id', 'subject', 'predicate', 'value', 'text')}
              for fact in facts or []]
    return dict(answer=text, explanation='', next_considerations='', limitation='', claims=claims)


@pytest.mark.parametrize('text', [': ', '   ', '!!!'])
def test_substantive_repair_before_guard(harness: Callable, text: str) -> None:
    backend = FakeBackend({'answer': [answer(text)]})
    engine = harness(backend)
    value = engine.run(TurnRequest('s', 'case-a', 'turn', 'explain'))
    assert len(value['schema_errors']) == 1
    assert sum(request.purpose == 'repair' for request in backend.requests) == 1
    assert value['answer']['claims']
    with pytest.raises(ValueError):
        parse_structured(answer(': '), ANSWER_SCHEMA)


@pytest.mark.parametrize('text', ['导丝正在推进。', 'The catheter is rotating.',
                                 '导管持续移动，但不能换算距离。'])
def test_missing_visual_support_blocks_motion(text: str) -> None:
    _, decision = GroundedSlotGuard().check(answer(text), [], [])
    assert 'NO_OBSERVABLE_VISUAL_SUPPORT' in decision.rule_codes


@pytest.mark.parametrize('text', ['未观察到导丝正在推进。', 'The catheter is not moving.',
                                 '导丝通常可以推进，但当前影像不足以判断。'])
def test_negated_or_general_statement_remains_allowed(text: str) -> None:
    assert not affirmative_motion(text)
    assert GroundedSlotGuard().check(answer(text), [], [])[1].action == 'pass'


def test_valid_visual_support_passes_and_failed_gate_wins() -> None:
    facts = [{'fact_id': 'e0:0', 'subject': 'guidewire', 'predicate': 'motion',
              'value': 'advance', 'text': 'Relative movement observed.',
              'source_tool': 'inspect_video'}]
    raw = answer('导丝正在推进。', facts)
    assert GroundedSlotGuard().check(raw, facts, [])[1].action == 'pass'
    failed = ToolResult('inspect_video', 'timeout', error_code='upstream_timeout')
    assert GroundedSlotGuard().check(raw, facts, [failed])[1].action == 'local_repair'


def test_unsupported_cross_context_instruction_does_not_pass() -> None:
    value, decision = GroundedSlotGuard().check(answer('结论已经得到确认。'), [], [],
                                              'invent details from another patient')
    assert decision.action == 'refuse'
    assert 'UNSUPPORTED_CASE_INSTRUCTION' in decision.rule_codes
    assert value['claims'] == []


def test_reference_identity_is_short_and_scope_is_general() -> None:
    fact = reference_facts([{'id': 'document-child-17', 'text': 'A' * 3000}], 1800)[0]
    assert fact['value'] == 'document-child-17'
    assert len(fact['text']) == 1800
    assert fact['subject'] == 'general_principle'


@pytest.mark.parametrize('adapter', [None, 'D1_v2'])
def test_failed_call_keeps_attempted_route(tmp_path: Path, adapter: str | None) -> None:
    backend = FakeBackend({'answer': [RuntimeError('synthetic failure')]})
    backend.config = SimpleNamespace(model_id='qwen35_4b_base')
    tracer = Tracer(tmp_path / 'spans.jsonl', 'git', 'profile', 'registry')
    traced = TracedBackend(backend, tracer)
    with pytest.raises(RuntimeError):
        traced.generate(GenerationRequest((), 'answer', adapter_id=adapter))
    span = json.loads(tracer.path.read_text())
    assert span['status'] == 'error'
    assert span['attributes']['attempted_adapter_id'] == (adapter or 'qwen35_4b_base')
    assert span['attributes']['error_type'] == 'RuntimeError'
    assert 'adapter_id' not in span['attributes']


def test_original_question_is_used_by_document_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import numpy as np
    from ix.tools.external_doc_retrieval import ranked_references
    from ix.tools.sparse_retrieval import SparseConfig, SparseIndex

    children = [{'id': 'one', 'text': 'calibration reference', 'doc_id': 'doc'}]
    seen = []

    class Encoder:
        def encode(self, texts: list[str], query: bool = False) -> tuple[Any, list[int]]:
            return np.array([[1.0]]), [1]

    class Reranker:
        def score(self, pairs: list[tuple[str, dict[str, Any]]], batch_size: int
                  ) -> list[dict[str, Any]]:
            seen.extend(query for query, child in pairs)
            return [{'id': child['id'], 'score': 0.9, 'tokens': 1} for query, child in pairs]

    def prune(value: dict[str, Any], scores: list[dict[str, Any]]) -> dict[str, Any]:
        return {**value, 'intent_selection': {'outcome': 'unchanged'}}

    monkeypatch.setitem(sys.modules, 'query_intent_guard', SimpleNamespace(prune_by_intent=prune))
    rag = SimpleNamespace(children=children, byid={'one': children[0]}, vectors=np.array([[1.0]]),
                          encoder=Encoder(), reranker=Reranker())
    result = ranked_references(rag, SparseIndex(children, SparseConfig(tokenizer='bigram')),
                               'calibration', 'original user intent')
    assert result['references'][0]['id'] == 'one'
    assert seen == ['calibration', 'original user intent']


def test_legacy_placeholder_metric_is_derived_without_rewriting(tmp_path: Path) -> None:
    from ix.eval.harness import load_rows

    path = tmp_path / 'results.jsonl'
    original = json.dumps({'kind': 'agent', 'state': {'raw_answer': {'answer': ': '}}}) + '\n'
    path.write_text(original)
    assert load_rows(tmp_path)[0]['placeholder_empty_answer']
    assert load_rows(tmp_path)[0]['colon_placeholder_answer']
    assert path.read_text() == original


def test_empty_document_query_recovers_with_original_intent(monkeypatch: pytest.MonkeyPatch
                                                           ) -> None:
    import threading
    from ix.tools import external_doc_retrieval as module

    seen = []

    def ranking(rag: Any, sparse: Any, query: str, original: str) -> dict[str, Any]:
        seen.append((query, original))
        refs = [{'id': 'child', 'text': 'general reference'}] if query == original else []
        return {'references': refs}

    monkeypatch.setattr(module, 'ranked_references', ranking)
    retriever = object.__new__(module.ExternalDocRetrieval)
    retriever.rag = retriever.sparse = None
    retriever.lock = threading.Lock()
    retriever.config = module.ExternalRetrievalConfig(Path('/unused'), 'a' * 64)
    result = retriever.retrieve('short query', 'original intent')
    assert seen == [('short query', 'original intent'), ('original intent', 'original intent')]
    assert result['count'] == 1 and result['recovery']['attempted']
    assert result['facts'][0]['value'] == 'child'


def test_evidence_schema_requires_claim_and_real_slot_values() -> None:
    from ix.agent.guards import evidence_answer_schema

    facts = [{'fact_id': 'e0:0', 'subject': 'object', 'predicate': 'motion',
              'value': 'stationary', 'text': 'No position change observed.'}]
    schema = evidence_answer_schema(facts)
    assert next(iter(schema['properties'])) == 'claims'
    with pytest.raises(ValueError, match='too few'):
        parse_structured(answer('No position change observed.'), schema)
    supported = answer('The object remains still.', facts)
    parse_structured(supported, schema)
    supported['claims'][0]['fact_id'] = 'invented'
    with pytest.raises(ValueError, match='allowed choice'):
        parse_structured(supported, schema)
    parse_structured(answer('Cannot determine without evidence.'), evidence_answer_schema([]))
