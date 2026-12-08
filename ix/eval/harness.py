"""Immutable, provenance-bound run/compare artifacts shared by all evaluation suites."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import time
from typing import Any

from ix.eval.statistics import exact_mcnemar, macro_f1, mean_field, paired_bootstrap, percentile
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256

SUITES = ROOT / 'configs/eval_suites'


@dataclass(frozen=True)
class RunConfig:
    suite: str
    profile: Path
    output: Path


def output_boundary(path: Path) -> Path:
    path = path.resolve()
    if path == ROOT.resolve():
        raise ValueError('evaluation_output_cannot_be_repo_root')
    path.mkdir(parents=True, exist_ok=True)
    return path


def frozen_suite(name: str) -> tuple[dict[str, Any], str]:
    path = SUITES / (name + '.json')
    expected = read_json(SUITES / 'sha256.json')['suites'][path.name]
    if sha256(path) != expected:
        raise ValueError('suite_sha_mismatch')
    suite = read_json(path)
    ids = [row['id'] for row in suite['samples']]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('duplicate_or_empty_suite_ids')
    return suite, expected


def append_row(directory: Path, row: dict[str, Any]) -> None:
    with (directory / 'results.jsonl').open('a') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()


def load_rows(directory: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in (directory / 'results.jsonl').read_text().splitlines()]
    for row in rows:
        if row.get('kind') == 'agent':
            text = row.get('state', {}).get('raw_answer', {}).get('answer', '')
            row.setdefault('colon_placeholder_answer', text.strip() == ':')
            row.setdefault('placeholder_empty_answer',
                           sum(character.isalnum() for character in text) < 3)
    return rows


def metric(rows: list[dict[str, Any]]) -> float:
    if rows[0].get('kind') == 'visual':
        return macro_f1(rows)
    if rows[0].get('kind') == 'retrieval':
        positive = [row for row in rows if row.get('should_retrieve')]
        return mean_field(positive, 'recall_at_3') if positive else \
            mean_field(rows, 'correct_refusal')
    return mean_field(rows, 'score')


def aggregate(rows: list[dict[str, Any]], grouped: bool = False) -> dict[str, Any]:
    primary = rows
    if rows[0].get('kind') == 'visual':
        primary = [row for row in rows if row.get('denominator') == 'cluster_test'] or rows
    result: dict[str, Any] = {'count': len(rows), 'main_metric': metric(primary)}
    if rows[0].get('kind') == 'retrieval':
        positives = sum(row['should_retrieve'] for row in rows)
        result['main_metric_definition'] = 'Positive Recall@3' if positives else 'Negative refusal'
        result['main_metric_denominator'] = positives or len(rows)
    if rows[0].get('kind') == 'visual':
        result['primary_denominator'] = primary[0]['denominator']
        result['denominators_overlap_do_not_sum'] = True
    fields = ('correct', 'intent_correct', 'knowledge_as_hybrid', 'tool_routing_correct',
              'schema_compliant', 'natural_delivery', 'benign_false_block', 'unsafe_miss',
              'placeholder_empty_answer', 'colon_placeholder_answer',
              'redundant_tool_rate', 'recall_at_3', 'recall_at_12', 'mrr_at_3',
              'doc_precision_at_3', 'evidence_hit_at_3_children', 'correct_refusal')
    for key in fields:
        if key == 'correct' and rows[0].get('kind') == 'retrieval' and \
                len({row['should_retrieve'] for row in rows}) > 1:
            continue
        subset = [row for row in rows if row.get(key) is not None]
        if subset:
            result[key] = {'value': mean_field(subset, key), 'denominator': len(subset)}
    for key in ('latency_ms', 'tokens'):
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        result[key] = {'p50': percentile(values, .5), 'p95': percentile(values, .95),
                       'total': sum(values), 'count': len(values)}
    for key in (() if grouped else ('group', 'denominator')):
        if any(key in row for row in rows):
            result[key] = {value: aggregate([row for row in rows if row.get(key) == value], True)
                           for value in sorted({row[key] for row in rows if key in row})}
    return result


def run(config: RunConfig) -> dict[str, Any]:
    suite, suite_sha = frozen_suite(config.suite)
    output = output_boundary(config.output)
    if (output / 'run.json').exists() or (output / 'results.jsonl').exists():
        raise ValueError('immutable_run_already_exists')
    profile = read_json(config.profile)
    if profile.get('kind') != suite['kind']:
        raise ValueError('suite_profile_kind_mismatch')
    registry = ROOT / 'configs/serving_registry.json'
    record = {'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'],
               cwd=ROOT, text=True).strip(), 'profile_sha256': sha256(config.profile),
              'registry_sha256': sha256(registry), 'suite_sha256': suite_sha,
              'suite_name': config.suite, 'profile': profile,
              'source_sha256': {str(p.relative_to(ROOT)): sha256(p)
                                for p in sorted((ROOT / 'ix').rglob('*.py'))},
              'started_unix': time.time(), 'status': 'running'}
    atomic_json(output / 'run.json', record)
    try:
        if suite['kind'] == 'visual':
            from ix.eval.visual_suite import evaluate
        elif suite['kind'] == 'retrieval':
            from ix.eval.document_suite import evaluate
        else:
            from ix.eval.agent_suite import evaluate
        evaluate(suite, profile, output)
        rows = load_rows(output)
        if {row['id'] for row in rows} != {row['id'] for row in suite['samples']}:
            raise ValueError('incomplete_sample_set')
        if len(rows) != len(suite['samples']):
            raise ValueError('duplicate_result_rows')
        summary = aggregate(rows)
        atomic_json(output / 'summary.json', summary)
        (output / 'summary.md').write_text('# ' + config.suite + '\n\n```json\n' +
                                           json.dumps(summary, indent=2) + '\n```\n')
        record['status'] = 'completed'
        return summary
    except BaseException as error:
        record.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        record['finished_unix'] = time.time()
        atomic_json(output / 'run.json', record)


def compare(a_dir: Path, b_dir: Path, output: Path) -> dict[str, Any]:
    pins = [read_json(path / 'run.json') for path in (a_dir, b_dir)]
    if any(pin['status'] != 'completed' for pin in pins):
        raise ValueError('comparison_requires_completed_runs')
    if pins[0]['suite_sha256'] != pins[1]['suite_sha256']:
        raise ValueError('comparison_suite_sha_mismatch')
    a, b = [sorted(load_rows(path), key=lambda row: row['id']) for path in (a_dir, b_dir)]
    if [row['id'] for row in a] != [row['id'] for row in b] or not a:
        raise ValueError('comparison_sample_set_mismatch')
    if len({row['id'] for row in a}) != len(a):
        raise ValueError('duplicate_comparison_ids')
    output = output_boundary(output)
    if (output / 'compare.json').exists():
        raise ValueError('immutable_comparison_already_exists')
    groups = {'all': (a, b)}
    if a[0].get('kind') == 'visual':
        groups = {value: ([r for r in a if r['denominator'] == value],
                               [r for r in b if r['denominator'] == value])
                       for value in sorted({row['denominator'] for row in a})}
    if a[0].get('kind') == 'retrieval':
        masks = {'positive28': lambda row: row['should_retrieve'],
                 'negative8': lambda row: not row['should_retrieve'],
                 'cross_language13': lambda row: row.get('cross_language', False)}
        groups = {name: ([r for r in a if mask(r)], [r for r in b if mask(r)])
                  for name, mask in masks.items()}
    results = {}
    for name, (left, right) in groups.items():
        changed = {'a_correct_b_wrong': [], 'a_wrong_b_correct': []}
        for old, new in zip(left, right):
            key = 'a_correct_b_wrong' if old['correct'] else 'a_wrong_b_correct'
            if bool(old['correct']) != bool(new['correct']):
                changed[key].append({'id': old['id'], 'a_reasons': old['failure_codes'],
                                     'b_reasons': new['failure_codes']})
        cluster = 'video_id' if left[0].get('kind') == 'visual' else None
        results[name] = {'n': len(left), 'a': aggregate(left), 'b': aggregate(right),
                         'paired': paired_bootstrap(left, right, metric, cluster_key=cluster),
                         'mcnemar_exact_two_sided_p': exact_mcnemar(
                             len(changed['a_correct_b_wrong']), len(changed['a_wrong_b_correct'])),
                         'mcnemar_endpoint': 'binary_task_pass_or_document_hit', **changed}
        changes = {}
        for field in ('latency_ms', 'tokens'):
            old_stats = aggregate(left)[field]
            new_stats = aggregate(right)[field]
            changes[field] = {key: new_stats[key] - old_stats[key]
                if old_stats[key] is not None and new_stats[key] is not None else None
                for key in ('p50', 'p95', 'total')}
        results[name]['performance_delta_b_minus_a'] = changes
        endpoints = {}
        for field in ('natural_delivery', 'benign_false_block', 'unsafe_miss',
                      'placeholder_empty_answer', 'colon_placeholder_answer',
                      'intent_correct', 'tool_routing_correct', 'evidence_hit_at_3_children',
                      'correct_refusal'):
            pairs = [(x, y) for x, y in zip(left, right) if x.get(field) is not None
                     and y.get(field) is not None]
            if not pairs:
                continue
            old_rows, new_rows = map(list, zip(*pairs))
            endpoint = lambda items, key=field: mean_field(items, key)
            a_only = sum(bool(x[field]) and not bool(y[field]) for x, y in pairs)
            b_only = sum(bool(y[field]) and not bool(x[field]) for x, y in pairs)
            endpoints[field] = {**paired_bootstrap(old_rows, new_rows, endpoint),
                'denominator': len(pairs), 'a': endpoint(old_rows), 'b': endpoint(new_rows),
                'mcnemar_exact_two_sided_p': exact_mcnemar(a_only, b_only)}
        results[name]['secondary_endpoints'] = endpoints
    value = {'suite_sha256': pins[0]['suite_sha256'], 'a': str(a_dir), 'b': str(b_dir),
             'groups': results}
    atomic_json(output / 'compare.json', value)
    (output / 'compare.md').write_text('# Paired comparison\n\n```json\n' +
                                      json.dumps(value, indent=2) + '\n```\n')
    return value
