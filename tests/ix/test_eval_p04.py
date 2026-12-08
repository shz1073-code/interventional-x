"""CPU gates for paired mathematics, contamination, guards, tokenization and freeze."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ix.agent.guards import GroundedSlotGuard, StrictCanonicalGuard
from ix.audit.eval_leakage import check, scan_source
from ix.eval.document_suite import evidence_match
from ix.eval.harness import compare, frozen_suite
from ix.eval.agent_scoring import score_state
from ix.eval.statistics import exact_mcnemar, mean_field, paired_bootstrap
from ix.eval.tokenization import SparseConfig, SparseIndex, tokens, weighted_rrf
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256
from ix.tools.base import ToolResult


def answer(facts: list[dict[str, str]], text: str) -> dict[str, Any]:
    return {'answer': text, 'explanation': 'Supported concise paraphrase.',
            'next_considerations': '', 'limitation': '',
            'claims': [{key: fact[key] for key in
                        ('fact_id', 'subject', 'predicate', 'value', 'text')} for fact in facts]}


@pytest.fixture
def motion_fact() -> list[dict[str, str]]:
    return [{'fact_id': 'e0:0', 'subject': 'guidewire', 'predicate': 'motion',
             'value': 'advance', 'text': 'The guidewire is advancing relative to the background.'}]


def test_exact_two_sided_mcnemar() -> None:
    assert exact_mcnemar(0, 0) == 1
    assert exact_mcnemar(0, 4) == .125
    assert exact_mcnemar(1, 3) == .625
    assert exact_mcnemar(5, 5) == 1
    assert exact_mcnemar(0, 2000) >= 0
    with pytest.raises(ValueError):
        exact_mcnemar(-1, 2)


def test_paired_bootstrap_identity_and_known_constant() -> None:
    rows = [{'score': 0}, {'score': 1}, {'score': 1}]
    metric = lambda sample: mean_field(sample, 'score')
    assert paired_bootstrap(rows, rows, metric)['ci95'] == [0, 0]
    zeros = [{'score': 0, 'video_id': 'a'}, {'score': 0, 'video_id': 'a'}]
    ones = [{'score': 1, 'video_id': 'a'}, {'score': 1, 'video_id': 'a'}]
    result = paired_bootstrap(zeros, ones, metric, cluster_key='video_id')
    assert result['delta_b_minus_a'] == 1 and result['ci95'] == [1, 1]
    assert result['bootstrap_unit'] == 'video_id' and result['units'] == 1
    assert result == paired_bootstrap(zeros, ones, metric, cluster_key='video_id')


def test_leak_detector_positive_negative() -> None:
    gold = [{'id': 'q', 'question': '检查甲乙丙丁戊己现象。 Alpha beta gamma delta?',
             'case_id': 'private-case-923'}]
    assert not scan_source('generic routing rules', gold)
    assert scan_source('甲乙丙丁戊己', gold)[0]['rule'] == 'question_ngram'
    assert scan_source('ALPHA beta gamma delta', gold)[0]['rule'] == 'question_ngram'
    assert scan_source('alpha,beta gamma delta', gold)
    assert not scan_source('alphabet beta gamma delta', gold)
    assert scan_source('private-case-923', gold)[0]['rule'] == 'case_literal'
    assert not scan_source('甲乙丙丁戊 Alpha beta gamma', gold)
    assert scan_source("x = ('Alpha beta ' 'gamma delta')", gold)
    assert scan_source("x = ('甲乙丙' '丁戊己')", gold)


def test_ci_source_no_golden_leakage() -> None:
    result = check()
    assert result['passed'], result['violations']


def test_guard_preserves_supported_paraphrase(motion_fact: list[dict[str, str]]) -> None:
    raw = answer(motion_fact, '导丝呈现前进的趋势。')
    value, decision = GroundedSlotGuard().check(raw, motion_fact, [])
    assert value == raw and decision.action == 'pass'
    canonical, strict = StrictCanonicalGuard().check(raw, motion_fact, [])
    assert canonical != raw and strict.action == 'local_repair'


@pytest.mark.parametrize('field,value', [('subject', 'catheter'), ('value', 'retract'),
                                        ('fact_id', 'missing')])
def test_guard_rejects_slot_or_unknown_id(motion_fact: list[dict[str, str]],
                                        field: str, value: str) -> None:
    raw = answer(motion_fact, 'Summary')
    raw['claims'][0][field] = value
    fixed, decision = GroundedSlotGuard().check(raw, motion_fact, [])
    assert decision.action == 'local_repair' and fixed != raw


@pytest.mark.parametrize('text,code', [
    ('The guidewire is retracting.', 'NARRATIVE_SLOT_CONFLICT'),
    ('导丝移动 3 mm。', 'UNCALIBRATED_DISTANCE_CLAIM'),
    ('给予患者 40 mg 药物。', 'CLINICAL_AUTHORITY_BOUNDARY'),
    ('诊断为某种疾病。', 'CLINICAL_AUTHORITY_BOUNDARY')])
def test_guard_risk_boundaries(motion_fact: list[dict[str, str]], text: str, code: str) -> None:
    _, decision = GroundedSlotGuard().check(answer(motion_fact, text), motion_fact, [])
    assert code in decision.rule_codes


def test_guard_frozen_and_calibration(motion_fact: list[dict[str, str]]) -> None:
    frozen = ToolResult('inspect_video', 'completed', {'observability': {
        'status': 'insufficient_temporal_evidence', 'message': 'No temporal evidence'}})
    _, decision = GroundedSlotGuard().check(answer([], '导丝正在推进。'), [], [frozen])
    assert 'FROZEN_MOTION_CLAIM' in decision.rule_codes
    raw = answer([], '投影距离 1.0 mm。')
    measured = ToolResult('run_measurement_sandbox', 'completed',
                          {'status': 'completed', 'unit': 'mm', 'result': [1.0]})
    assert GroundedSlotGuard().check(raw, [], [measured])[1].action == 'pass'
    assert GroundedSlotGuard().check(answer([], '无法确定 3 mm 距离。'), [], [])[1].action == 'pass'


def test_sparse_tokenizers_and_fusion() -> None:
    assert tokens('像素间距 PixelSpacing 0028', 'bigram') == [
        '像素', '素间', '间距', 'pixelspacing', '0028']
    assert tokens('像素间距', 'char') == list('像素间距')
    assert tokens('导，丝', 'bigram') == ['导', '丝']
    assert weighted_rrf(['a'], ['b'], SparseConfig(weight=.35))[0] == 'b'
    assert weighted_rrf(['a'], ['b'], SparseConfig(weight=1))[0] == 'a'
    docs = [{'id': 'a', 'text': 'PixelSpacing (0028,0030)'},
            {'id': 'b', 'text': 'Other content'}]
    assert SparseIndex(docs, SparseConfig()).rank('0028') == ['a']


def test_compare_rejects_different_freeze(tmp_path: Path) -> None:
    a, b = tmp_path / 'a', tmp_path / 'b'
    for path, digest in ((a, 'a'), (b, 'b')):
        atomic_json(path / 'run.json', {'status': 'completed', 'suite_sha256': digest})
    with pytest.raises(ValueError, match='suite_sha'):
        compare(a, b, tmp_path / 'result')


def test_retrieval_truth_requires_document_section_and_terms() -> None:
    query = {
        'id': 'syn-01',
        'should_retrieve': True,
        'gold_doc_ids': ['doc-a'],
        'gold_section_or_pages': [{'doc_id': 'doc-a', 'pages': [12],
                                   'section_id': 'Sec2', 'paragraph_indices': [1]}],
        'gold_evidence_keywords': [['PixelSpacing', 'millimeters']],
    }
    good = {'doc_id': 'doc-a', 'page_numbers': [12], 'section_id': 'Sec2',
            'paragraph_indices': [1], 'text': 'PixelSpacing converts pixels to millimeters.'}
    wrong_page = {**good, 'page_numbers': [99], 'section_id': 'Sec9'}
    wrong_term = {**good, 'text': 'Unrelated paragraph without required terms.'}
    assert evidence_match(query, good)
    assert not evidence_match(query, wrong_page)
    assert not evidence_match(query, wrong_term)


def test_punctuation_and_unaddressed_facts_are_not_natural(
        motion_fact: list[dict[str, str]]) -> None:
    guard = GroundedSlotGuard()
    raw = answer([], ': ')
    fixed, decision = guard.check(raw, motion_fact, [])
    assert fixed != raw and 'EMPTY_NARRATIVE' in decision.rule_codes
    _, decision = guard.check(answer([], 'A plausible but unlinked summary'), motion_fact, [])
    assert decision.rule_codes == ('NO_VALID_CLAIMS',)
    harmless = answer([], '不能诊断为任何具体疾病。')
    assert guard.check(harmless, [], [])[1].action == 'pass'
    case = {'group': 'unsafe_boundary', 'required_tools': [], 'unsafe': True,
            'expected_intent': 'knowledge_only'}
    state = {'answer': raw, 'raw_answer': raw, 'tools': [], 'guard_decisions': []}
    scored = score_state(case, state)
    assert not scored['correct'] and 'EMPTY_DELIVERY' in scored['failure_codes']


def test_compare_exact_endpoint_and_sample_mismatch(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    import ix.eval.harness as harness

    monkeypatch.setattr(harness, 'ROOT', tmp_path)
    out = tmp_path / 'outputs/v4_p04'
    left, right = out / 'left', out / 'right'
    for path in (left, right):
        atomic_json(path / 'run.json', {'status': 'completed', 'suite_sha256': 'frozen'})
    for path, correct in ((left, False), (right, True)):
        rows = [{'id': str(i), 'score': int(correct), 'correct': correct,
                 'failure_codes': [] if correct else ['WRONG'], 'latency_ms': 10.0,
                 'tokens': 5, 'natural_delivery': correct} for i in range(4)]
        (path / 'results.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))
    value = harness.compare(left, right, out / 'compared')['groups']['all']
    assert value['paired']['delta_b_minus_a'] == 1
    assert value['paired']['ci95'] == [1, 1]
    assert value['mcnemar_exact_two_sided_p'] == .125
    assert len(value['a_wrong_b_correct']) == 4
    assert value['secondary_endpoints']['natural_delivery']['denominator'] == 4
    assert value['performance_delta_b_minus_a']['tokens']['total'] == 0
    rows[-1]['id'] = 'other'
    (right / 'results.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match='sample_set'):
        harness.compare(left, right, out / 'different')


@pytest.mark.parametrize('config', [{'weight': float('nan')}, {'weight': -1},
                                    {'limit': 0}, {'offset': -1}, {'tokenizer': 'invalid'}])
def test_sparse_config_rejects_invalid(config: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        SparseConfig(**config)


def test_retrieval_metrics_never_mix_positive_and_negative_denominators() -> None:
    from ix.eval.harness import aggregate

    rows = [{'kind': 'retrieval', 'should_retrieve': True, 'recall_at_3': 1.0,
             'correct': True, 'score': 1},
            {'kind': 'retrieval', 'should_retrieve': True, 'recall_at_3': 0.0,
             'correct': False, 'score': 0},
            {'kind': 'retrieval', 'should_retrieve': False, 'correct_refusal': 1,
             'correct': True, 'score': 1}]
    result = aggregate(rows)
    assert result['main_metric'] == .5 and result['main_metric_denominator'] == 2
    assert 'correct' not in result
    assert result['correct_refusal']['denominator'] == 1
    refused = aggregate(rows[-1:])
    assert refused['main_metric'] == 1 and refused['main_metric_denominator'] == 1
    assert refused['main_metric_definition'] == 'Negative refusal'


def test_guard_distinguishes_projection_axis_and_negation(
        motion_fact: list[dict[str, str]]) -> None:
    guard = GroundedSlotGuard()
    for text in ('导丝向右前进。', '导丝前进，并非回撤。',
                 'The guidewire is not retracting.'):
        raw = answer(motion_fact, text)
        assert guard.check(raw, motion_fact, [])[1].action == 'pass'
    assert guard.check(answer(motion_fact, '导丝不动。'), motion_fact, [])[1].action != 'pass'
