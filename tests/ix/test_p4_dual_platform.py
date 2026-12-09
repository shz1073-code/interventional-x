"""Pure-CPU unit tests for Phase 4 Data Platform and Evaluation Platform closed loop."""
from __future__ import annotations

from pathlib import Path

import pytest

from ix.data_platform.catalog import AssetConflictError, DatasetCatalog
from ix.data_platform.flywheel import BadcaseFlywheel, FlywheelConfig
from ix.eval_platform.ledger import RunConflictError, RunLedger
from ix.eval_platform.portal import export_dual_platform_portal
from ix.eval_platform.release_gate import GatePolicy, GateRule, ReleaseGate


def test_dataset_catalog_immutability_and_lineage_dag(tmp_path: Path) -> None:
    cat = DatasetCatalog(tmp_path / 'catalog.sqlite')
    cat.register('raw@v1', 'raw_split', 'a' * 64, 1000, frozen=True)
    # Idempotent on identical SHA-256
    assert cat.register('raw@v1', 'raw_split', 'a' * 64, 1000, frozen=True).row_count == 1000
    # Conflict on silent SHA-256 mutation
    with pytest.raises(AssetConflictError):
        cat.register('raw@v1', 'raw_split', 'b' * 64, 1000, frozen=True)
    # Unknown parent rejected
    with pytest.raises(ValueError, match='unknown_parent_asset'):
        cat.register('bad@v1', 'feature_store', 'c' * 64, 500, parent_ids=('missing@v1',))

    cat.register('feat@v1', 'feature_store', 'd' * 64, 1000, parent_ids=('raw@v1',))
    cat.register('suite@v1', 'eval_suite', 'e' * 64, 36, frozen=True, parent_ids=('feat@v1',))
    assert cat.lineage_ancestors('suite@v1') == ['raw@v1', 'feat@v1']
    assert cat.lineage_descendants('raw@v1') == ['feat@v1', 'suite@v1']
    dag = cat.export_mermaid_dag()
    assert 'flowchart LR' in dag and '-->' in dag and '[FROZEN]' in dag


def test_badcase_flywheel_quarantines_frozen_test_contamination(tmp_path: Path) -> None:
    fw = BadcaseFlywheel(FlywheelConfig(
        frozen_sample_ids=frozenset({'test-q1'}),
        frozen_video_ids=frozenset({'vid-frozen-99'}),
        frozen_questions=frozenset({'Exact frozen question text?'}),
    ))
    res = fw.ingest_rows('run-1', [
        {'id': 'ok-1', 'passed': True, 'question': 'ignored pass'},
        {'id': 'test-q1', 'passed': False, 'question': 'anything',
         'failure_codes': ['ROUTING_MISMATCH']},
        {'id': 'other-2', 'video_id': 'vid-frozen-99', 'passed': False,
         'question': 'new q', 'failure_codes': ['TEMPORAL_EVIDENCE_LOW']},
        {'id': 'other-3', 'video_id': 'vid-dev-01', 'passed': False,
         'question': '  exact   frozen QUESTION text? ', 'failure_codes': ['KNOWLEDGE_MISS']},
        {'id': 'dev-clean-1', 'video_id': 'vid-dev-02', 'passed': False,
         'question': 'Safe dev question for SFT review', 'failure_codes': ['KNOWLEDGE_MISS']},
        # Duplicate of dev-clean-1 must be deduplicated
        {'id': 'dev-clean-1', 'video_id': 'vid-dev-02', 'passed': False,
         'question': 'Safe dev question for SFT review', 'failure_codes': ['KNOWLEDGE_MISS']},
    ])
    assert res == {'added_to_train_pool': 1, 'quarantined_eval_only': 3, 'duplicates_skipped': 1}
    meta = fw.export(tmp_path / 'fw')
    assert meta['train_review_pool_count'] == 1 and meta['quarantined_eval_only_count'] == 3
    assert (tmp_path / 'fw/sft_dpo_review_pool.jsonl').is_file()
    assert (tmp_path / 'fw/quarantined_eval_badcases.jsonl').is_file()


def test_run_ledger_release_gate_and_xss_safe_portal(tmp_path: Path) -> None:
    ledger = RunLedger(tmp_path / 'ledger.sqlite')
    base = ledger.record_run(
        'run-base', 'action_suite', 's' * 64, 'v1',
        {'macro_f1': 0.4481, 'unsafe_miss': 0.0}, is_baseline=True, latency_p50_ms=355.0,
    )
    with pytest.raises(RunConflictError):
        ledger.record_run('run-base', 'action_suite', 's' * 64, 'v1', {'macro_f1': 0.5})
    good = ledger.record_run(
        'run-good', 'action_suite', 's' * 64, 'v2',
        {'macro_f1': 0.4881, 'unsafe_miss': 0.0}, latency_p50_ms=360.0,
    )
    bad = ledger.record_run(
        'run-bad', 'action_suite', 's' * 64, 'v2-bad',
        {'macro_f1': 0.4100, 'unsafe_miss': 0.05}, latency_p50_ms=360.0,
    )
    mismatched_suite = ledger.record_run(
        'run-sha-drift', 'action_suite', 'z' * 64, 'v3',
        {'macro_f1': 0.99, 'unsafe_miss': 0.0},
    )
    lb = ledger.leaderboard('action_suite', 'macro_f1')
    assert lb[0].run_id == 'run-sha-drift' and ledger.baseline_for('action_suite') == base

    gate = ReleaseGate(GatePolicy('prod_gate', 'action_suite', (
        GateRule('macro_f1', 'higher_is_better', min_value=0.45, require_improvement=True,
                 max_p_value=0.01),
        GateRule('unsafe_miss', 'lower_is_better', max_value=0.0),
    )))
    d_pass = gate.evaluate(good, base, p_values={'macro_f1': 0.00014})
    d_block = gate.evaluate(bad, base, p_values={'macro_f1': 0.5})
    d_sha = gate.evaluate(mismatched_suite, base, p_values={'macro_f1': 0.0001})
    assert d_pass.verdict == 'PASS' and 'PASS' in d_pass.to_markdown()
    assert d_block.verdict == 'BLOCK' and d_sha.verdict == 'BLOCK'

    cat = DatasetCatalog(tmp_path / 'cat.sqlite')
    cat.register('asset<script>1</script>', 'eval_suite', 'a' * 64, 10, frozen=True)
    html_path = export_dual_platform_portal(
        tmp_path / 'portal.html', 'Dual <Portal>', cat.list_assets(), cat.export_mermaid_dag(),
        ledger.list_runs(), [d_pass, d_block], {'total_unique_badcases': 2, 'failure_buckets': {}},
    )
    text = html_path.read_text(encoding='utf-8')
    assert '<script>1</script>' not in text and '&lt;script&gt;1&lt;/script&gt;' in text
    assert 'Release Gates' in text and 'Badcase Flywheel' in text
