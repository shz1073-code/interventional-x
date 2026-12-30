"""v8 P0 hardening tests: validation, tracer, catalog, executor, vision, orchestrator."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from ix.agent.observability_gate import ObservabilityGate
from ix.agent.orchestrator import Orchestrator, TurnRequest
from ix.backends.fake import FakeBackend
from ix.config.schema import ToolPolicy, load_profile
from ix.config.validation import validate
from ix.data_platform.catalog import DatasetCatalog
from ix.obs import tracer as tracer_mod
from ix.obs.runtime import ROOT
from ix.obs.tracer import Tracer
from ix.registry.case_registry import CaseRegistry
from ix.tools.adapters import CapabilityAdapters, CapabilityTool
from ix.tools.base import ToolContext
from ix.tools.executor import ToolExecutor
from ix.vision.power_submodular_decoder import TAUS, WEIGHTS, _tiou_vec, decode_power_or_two_stage
from ix.vision.rational_interval_ops import (
    build_rational_index,
    multi_threshold_submodular_decode,
    project_intensity,
    transpose_intensity,
)


def test_validation_oneof_anyof_minimum_maximum() -> None:
    call_schema: dict[str, Any] = {
        'oneOf': [
            {
                'type': 'object',
                'required': ['name', 'arguments'],
                'additionalProperties': False,
                'properties': {
                    'name': {'type': 'string', 'enum': ['inspect_video']},
                    'arguments': {
                        'type': 'object', 'properties': {}, 'additionalProperties': False,
                    },
                },
            },
            {
                'type': 'object',
                'required': ['name', 'arguments'],
                'additionalProperties': False,
                'properties': {
                    'name': {'type': 'string', 'enum': ['inspect_video_window']},
                    'arguments': {
                        'type': 'object',
                        'required': ['start', 'stop'],
                        'additionalProperties': False,
                        'properties': {
                            'start': {'type': 'integer', 'minimum': 0, 'maximum': 100},
                            'stop': {'type': 'integer', 'minimum': 1, 'maximum': 100},
                        },
                    },
                },
            },
        ]
    }
    assert validate({'name': 'inspect_video', 'arguments': {}}, call_schema)['name'] == (
        'inspect_video'
    )
    assert validate(
        {'name': 'inspect_video_window', 'arguments': {'start': 0, 'stop': 15}}, call_schema
    )['arguments']['stop'] == 15

    # Rejects unknown tool arguments and out-of-range minimum/maximum
    with pytest.raises(ValueError, match='matched 0 oneOf'):
        validate({'name': 'inspect_video', 'arguments': {'bad': 1}}, call_schema)
    with pytest.raises(ValueError, match='matched 0 oneOf'):
        validate({'name': 'inspect_video_window', 'arguments': {'start': -1, 'stop': 10}},
                 call_schema)
    with pytest.raises(ValueError, match='matched 0 oneOf'):
        validate({'name': 'inspect_video_window', 'arguments': {'start': 0, 'stop': 101}},
                 call_schema)

    # oneOf rejects ambiguous multi-match
    ambig = {'oneOf': [{'type': 'number', 'minimum': 0}, {'type': 'number', 'maximum': 10}]}
    with pytest.raises(ValueError, match='matched 2 oneOf'):
        validate(5, ambig)
    assert validate(15, ambig) == 15

    # anyOf accepts >= 1 match and rejects 0 matches
    any_schema = {'anyOf': [{'type': 'integer', 'minimum': 10}, {'type': 'string', 'minLength': 2}]}
    assert validate(12, any_schema) == 12
    assert validate('ok', any_schema) == 'ok'
    with pytest.raises(ValueError, match='anyOf'):
        validate(5, any_schema)
    with pytest.raises(ValueError, match='minimum'):
        validate(True, {'minimum': 0})


def test_tracer_contextvar_recovery_on_io_and_serialization_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_path = tmp_path / 'spans.jsonl'
    tr = Tracer(log_path, 'git', 'prof', 'reg')

    # Serialization failure (NaN in attributes) must still reset ContextVar cleanly
    with pytest.raises(ValueError):
        with tr.span('outer') as outer:
            assert tr.parent.get() is outer
            with pytest.raises(ValueError):
                with tr.span('inner_nan') as inner:
                    inner.attributes['bad'] = float('nan')
            # Outer span MUST still be active, not stuck on inner_nan
            assert tr.parent.get() is outer
            outer.attributes['bad_outer'] = float('nan')
    assert tr.parent.get() is None

    # I/O failure (path replaced by directory) must also reset ContextVar cleanly
    dir_path = tmp_path / 'dir_as_file'
    dir_path.mkdir()
    bad_tr = Tracer(log_path, 'git', 'prof', 'reg')
    bad_tr.path = dir_path
    with pytest.raises(OSError):
        with bad_tr.span('io_fail'):
            assert bad_tr.parent.get() is not None
    assert bad_tr.parent.get() is None

    # Non-POSIX fallback (_fcntl=None) writes valid JSONL cleanly
    monkeypatch.setattr(tracer_mod, '_fcntl', None)
    with tr.span('portable', {'k': 1}) as sp:
        assert tr.parent.get() is sp
    assert tr.parent.get() is None
    rows = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines()]
    assert any(r['stage'] == 'portable' for r in rows)


def test_catalog_concurrent_writes_and_mermaid_escaping(tmp_path: Path) -> None:
    cat = DatasetCatalog(tmp_path / 'catalog.sqlite')
    cat.register('root_v1', 'raw_split', 'a' * 64, 100)

    def worker(idx: int) -> str:
        rec = cat.register(
            f'feat_{idx}', 'feature_store', f'{idx:064x}', idx + 1, parent_ids=('root_v1',),
        )
        return rec.asset_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        done = list(pool.map(worker, range(24)))
    assert len(set(done)) == 24
    assert len(cat.list_assets('feature_store')) == 24

    # Quotes and newlines in asset_id must be escaped cleanly in Mermaid output
    tricky_id = 'split "v2"\ninjected --> evil'
    cat.register(tricky_id, 'eval_suite', 'f' * 64, 10, frozen=True, parent_ids=('root_v1',))
    dag = cat.export_mermaid_dag()
    assert '&quot;v2&quot;' in dag
    assert 'injected --> evil' in dag  # inside quoted node label on single line
    # Every node declaration line must stay on a single line with balanced quotes
    node_lines = [line for line in dag.splitlines() if '["' in line]
    assert len(node_lines) == len(cat.list_assets())
    assert all(line.endswith('"]') for line in node_lines)


def test_executor_retries_failed_status_breaker_consistency_and_context_manager() -> None:
    # retry_safe=True retries structured {'status': 'failed'} and recovers
    calls = {'n': 0}

    def flaky_failed(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        calls['n'] += 1
        if calls['n'] < 3:
            return {'status': 'failed', 'error_code': 'transient_503'}
        return {'status': 'completed', 'ok': True}

    with ToolExecutor(
        [CapabilityTool('flaky', flaky_failed, retry_safe=True)],
        ToolPolicy(retries=2, breaker_failures=2),
    ) as ex:
        res = ex.execute('flaky', {}, ToolContext('case-a', 'q'))
        assert res.status == 'completed' and res.attempts == 3
        assert len(ex.circuits['flaky'].failures) == 0

    # Exhausting retries records exactly ONE circuit-breaker failure per execute() call
    always_fail = CapabilityTool(
        'always_bad',
        lambda args, ctx: {'status': 'failed', 'error_code': 'down'},
        retry_safe=True,
    )
    non_retry = CapabilityTool(
        'no_retry',
        lambda args, ctx: {'status': 'failed', 'error_code': 'down'},
        retry_safe=False,
    )
    clock = [0.0]
    with ToolExecutor(
        [always_fail, non_retry],
        ToolPolicy(retries=2, breaker_failures=2, breaker_cooldown_seconds=10),
        clock=lambda: clock[0],
    ) as ex2:
        r1 = ex2.execute('always_bad', {}, ToolContext('case-a', 'q'))
        assert r1.status == 'failed' and r1.attempts == 3
        assert len(ex2.circuits['always_bad'].failures) == 1
        assert ex2.circuits['always_bad'].open_until == 0.0
        r2 = ex2.execute('always_bad', {}, ToolContext('case-a', 'q'))
        assert r2.status == 'failed' and r2.attempts == 3
        assert ex2.circuits['always_bad'].open_until > 0.0
        assert ex2.execute('always_bad', {}, ToolContext('case-a', 'q')).status == 'circuit_open'

        nr = ex2.execute('no_retry', {}, ToolContext('case-a', 'q'))
        assert nr.status == 'failed' and nr.attempts == 1
    assert ex2.pool._shutdown is True


def _reference_two_stage_excl(
    grid: np.ndarray,
    quality: np.ndarray,
    budget: int,
    top_k_head: int,
    excl_tau: float,
) -> list[dict[str, Any]]:
    """Reference baseline using the legacy inner multi_threshold_submodular_decode(budget=1)."""
    g = np.asarray(grid, dtype=np.int64)
    q = np.asarray(quality, dtype=np.float64)
    n_cls = q.shape[1]
    head_pool: list[tuple[float, int, int]] = []
    for c in range(n_cls):
        for idx, score in multi_threshold_submodular_decode(g, q[:, c], top_k_head, TAUS, WEIGHTS):
            head_pool.append((float(score), c, int(idx)))
    head_pool.sort(key=lambda t: (-t[0], t[1], int(g[t[2], 0]), int(g[t[2], 1])))
    head = head_pool[:top_k_head]
    floor = min((h[0] for h in head), default=1.0)
    picked_by_cls: dict[int, set[int]] = {c: set() for c in range(n_cls)}
    for _, c, idx in head:
        picked_by_cls[c].add(idx)

    tail_raw: list[tuple[float, int, int]] = []
    for c in range(n_cls):
        rem = budget - len(picked_by_cls[c])
        if rem <= 0:
            continue
        field = np.power(q[:, c], 0.5).copy()
        for idx in picked_by_cls[c]:
            field[idx] = 0.0
            field[_tiou_vec(g[idx], g) >= excl_tau] = 0.0
        chosen = list(picked_by_cls[c])
        for _ in range(rem):
            sub = multi_threshold_submodular_decode(g, field, 1, TAUS, WEIGHTS)
            if not sub or sub[0][1] <= 0.0:
                break
            idx, score = sub[0]
            if idx in chosen:
                break
            chosen.append(idx)
            tail_raw.append((float(score), c, int(idx)))
            field[_tiou_vec(g[idx], g) >= excl_tau] = 0.0
    max_tail = max((t[0] for t in tail_raw), default=1.0)
    scale = (0.5 * floor / max_tail) if max_tail > 0.0 else 0.0
    out = [
        {'label': c, 'start': int(g[idx, 0]), 'stop': int(g[idx, 1]), 'score': s}
        for s, c, idx in head
    ]
    tail_raw.sort(key=lambda t: (-t[0], t[1], int(g[t[2], 0]), int(g[t[2], 1])))
    for s, c, idx in tail_raw:
        out.append({
            'label': c, 'start': int(g[idx, 0]), 'stop': int(g[idx, 1]), 'score': float(s * scale),
        })
    return out


def test_two_stage_excl_exact_parity_speedup_zero_intensity_and_empty_grid() -> None:
    # 1. Empty-grid handling in build_rational_index & multi_threshold_submodular_decode
    for empty_g, empty_q in [
        (np.empty((0, 2), dtype=np.int64), np.empty((0, 2), dtype=np.int64)),
        ([], []),
    ]:
        idx = build_rational_index(np.asarray(empty_g), np.asarray(empty_q), 1, 2)
        assert idx.size == 0 and len(idx.order) == 0
        assert project_intensity(np.empty(0), idx).shape == (0,)
        assert transpose_intensity(np.empty(0), idx).shape == (0,)
        assert multi_threshold_submodular_decode(np.asarray(empty_g), np.empty(0), budget=5) == []

    # 2. Step-0 zero-intensity CELF score must be 0.0 when neighborhood mass is 0
    disjoint = np.array([[0, 10], [100, 110], [200, 210]], dtype=np.int64)
    q_vec = np.array([0.95, 0.40, 0.80], dtype=np.float64)
    all_zero = multi_threshold_submodular_decode(
        disjoint, q_vec, budget=3, intensity=np.zeros(3),
    )
    assert all(score == 0.0 for _, score in all_zero)
    selective = multi_threshold_submodular_decode(
        disjoint, q_vec, budget=3, intensity=np.array([0.0, 2.0, 0.0]),
    )
    assert selective[0] == (1, pytest.approx(0.40))
    assert selective[1][1] == 0.0 and selective[2][1] == 0.0

    # 3. two_stage_excl exact bit-for-bit parity & speedup vs legacy inner decode(budget=1)
    rng = np.random.default_rng(2026)
    grid = np.unique(
        np.array([[i, i + d] for i in range(0, 400, 8) for d in (16, 32, 48, 64, 96)]),
        axis=0,
    )
    quality = rng.uniform(0.0, 0.95, size=(len(grid), 4))
    # Inject exact ties to verify deterministic argmax tie-breaking parity
    quality[10, 0] = quality[11, 0] = 0.77

    t0 = time.perf_counter()
    fast_out = decode_power_or_two_stage(
        grid, quality, mode='two_stage_excl', budget=35, top_k_head=4, excl_tau=0.5,
    )
    t_fast = time.perf_counter() - t0

    t1 = time.perf_counter()
    ref_out = _reference_two_stage_excl(grid, quality, budget=35, top_k_head=4, excl_tau=0.5)
    t_ref = time.perf_counter() - t1

    assert fast_out == ref_out
    assert t_fast < t_ref / 3.0


def test_orchestrator_evidence_aware_ab_recovery_under_tool_failure(
    tmp_path: Path,
    cases: CaseRegistry,
) -> None:
    visual_intent = {
        'query_type': 'visual_only', 'need_video': True,
        'need_knowledge': False, 'need_metadata': False,
    }
    profile = replace(
        load_profile(ROOT / 'configs/profiles/throughput_staging.json'),
        tools=ToolPolicy(retries=0, timeout_seconds=1),
    )

    def run_ab_trial(evidence_aware: bool, fail_times: int) -> dict[str, Any]:
        obs_calls = {'n': 0}

        def flaky_observe(case: Any, window: Any) -> dict[str, Any]:
            obs_calls['n'] += 1
            if obs_calls['n'] <= fail_times:
                return {'status': 'failed', 'error_code': 'vlm_transient_503'}
            return {'facts': [{
                'subject': 'guidewire', 'predicate': 'relative_position',
                'value': 'changed', 'text': '导丝相对背景向前推进。',
            }]}

        adapters = CapabilityAdapters(cases, ObservabilityGate(), flaky_observe, lambda q, o: {})
        # Wrap inspect_video so structured failure propagates directly as status='failed'
        raw_tools = adapters.tools()
        tools_list = []
        for t in raw_tools:
            if t.name == 'inspect_video':
                orig_fn = t.function

                def _wrapped(
                    args: dict[str, Any], ctx: ToolContext, fn: Any = orig_fn
                ) -> dict[str, Any]:
                    out = fn(args, ctx)
                    if out.get('error_code') == 'vlm_transient_503':
                        return {'status': 'failed', 'error_code': 'vlm_transient_503'}
                    return out

                t = CapabilityTool(
                    t.name, _wrapped, retry_safe=False, description=t.description,
                    argument_schema=t.argument_schema,
                )
            tools_list.append(t)

        with ToolExecutor(tools_list, profile.tools) as executor:
            backend = FakeBackend({'intent': [visual_intent]})
            orch = Orchestrator(
                backend, executor, cases, profile,
                Tracer(tmp_path / f'spans_{evidence_aware}_{fail_times}.jsonl',
                       'git', 'prof', 'reg'),
                evidence_aware=evidence_aware,
            )
            return orch.run(TurnRequest('s', 'case-a', f't-{evidence_aware}', '检查导丝运动'))

    # Transient failure (fails once, then succeeds):
    # Legacy evidence_aware=False treats failed attempt as satisfied -> 0 facts, false COMPLETE!
    legacy = run_ab_trial(evidence_aware=False, fail_times=1)
    assert legacy['tool_stop_code'] == 'EVIDENCE_COMPLETE'
    assert legacy['facts'] == []

    # Evidence-aware mode refuses to accept ATTEMPTED failure -> retries & recovers visual facts!
    hardened = run_ab_trial(evidence_aware=True, fail_times=1)
    assert hardened['tool_stop_code'] == 'EVIDENCE_COMPLETE'
    assert hardened['modality_states'] == {'visual': 'EVIDENCE_VALIDATED'}
    assert hardened['missing_required_modalities'] == []
    assert len(hardened['facts']) == 1
    assert hardened['planning_trace'][1]['modality_states'] == {'visual': 'ATTEMPTED'}

    # Permanent failure (always fails): evidence_aware=True NEVER reports EVIDENCE_COMPLETE!
    perm_fail = run_ab_trial(evidence_aware=True, fail_times=10)
    assert perm_fail['modality_states'] == {'visual': 'ATTEMPTED'}
    assert perm_fail['missing_required_modalities'] == ['visual']
    assert perm_fail['tool_stop_code'] != 'EVIDENCE_COMPLETE'

    # SUCCEEDED vs EVIDENCE_VALIDATED: mismatched case_id reaches SUCCEEDED, not validated
    bad_case_tool = CapabilityTool(
        'inspect_video',
        lambda args, ctx: {'status': 'completed', 'case_id': 'wrong-case', 'facts': []},
        argument_schema={'type': 'object', 'properties': {}, 'additionalProperties': False},
    )
    with ToolExecutor([bad_case_tool], profile.tools) as ex_bad:
        backend_bad = FakeBackend({
            'intent': [visual_intent],
            'plan': [
                {'calls': [{'name': 'inspect_video', 'arguments': {}}], 'done': False},
                {'calls': [], 'done': True},
                {'calls': [], 'done': True},
            ],
        })
        orch_bad = Orchestrator(
            backend_bad, ex_bad, cases, profile,
            Tracer(tmp_path / 'spans_mismatch.jsonl', 'git', 'prof', 'reg'),
            evidence_aware=True,
        )
        res_bad = orch_bad.run(TurnRequest('s', 'case-a', 't-mismatch', 'check'))
        assert res_bad['modality_states'] == {'visual': 'SUCCEEDED'}
        assert res_bad['missing_required_modalities'] == ['visual']
        assert res_bad['tool_stop_code'] == 'MISSING_REQUIRED_MODALITIES'


def test_v8_synced_modules_cli_entrypoint_and_worker_hardening(tmp_path: Path) -> None:
    import subprocess
    import sys

    import ix
    from ix.data_platform.flywheel import BadcaseFlywheel, FlywheelConfig
    from ix.eval.statistics import exact_mcnemar
    from ix.eval_platform.ledger import RunLedger
    from ix.eval_platform.release_gate import GatePolicy, GateRule, ReleaseGate
    from ix.serve import vllm_worker
    from ix.serve.vllm_worker import WorkerConfig, prepare_messages

    assert ix.__version__ == '8.0.0'
    help_out = subprocess.check_output([sys.executable, '-m', 'ix', '--help'], text=True)
    assert 'Interventional-X CLI' in help_out and 'demo' in help_out

    # Hardened flywheel nested-source quarantine & string failure_codes normalization
    fw = BadcaseFlywheel(FlywheelConfig(
        frozen_video_ids=frozenset({'frozen-v1'}),
        allowed_dev_video_ids=frozenset({'dev-v1'}),
    ))
    stats = fw.ingest_rows('r1', [
        {'id': 's1', 'video_id': 'dev-v1', 'source_clip': {'video_id': 'frozen-v1'},
         'passed': False, 'failure_codes': 'SPOOF_CODE'},
    ])
    assert stats['quarantined_eval_only'] == 1
    assert fw.summary()['quarantine_reasons']['frozen_eval_match'] == 1

    # Hardened ledger + release gate verified evidence & tamper detection
    metrics_file = tmp_path / 'cand.json'
    metrics_file.write_text(json.dumps({'metrics': {'f1': 0.72}}), encoding='utf-8')
    ledger = RunLedger(tmp_path / 'ledger.sqlite')
    cand = ledger.record_run(
        'c1', 's', 'a' * 64, 'v8', {'f1': 0.72}, source_path=metrics_file,
    )
    gate = ReleaseGate(GatePolicy(
        'p1', 's', (GateRule('f1', 'higher_is_better', min_value=0.70),),
        require_verified_evidence=True,
    ))
    assert gate.evaluate(cand, ledger=ledger).verdict == 'PASS'
    metrics_file.write_text(json.dumps({'metrics': {'f1': 0.99}}), encoding='utf-8')
    assert gate.evaluate(cand, ledger=ledger).verdict == 'BLOCK'

    # Log-space exact_mcnemar handles large discordant counts without overflow
    assert 0.0 <= exact_mcnemar(500, 600) <= 1.0

    # WorkerConfig removes broken audit_vllm_lora default & prepare_messages raises ValueError
    cfg = WorkerConfig('deterministic', tmp_path)
    assert cfg.worker_extension_cls is None
    assert 'Request' not in vllm_worker.__dict__
    with pytest.raises(ValueError, match='image_not_found'):
        prepare_messages(
            [{'role': 'user', 'content': [
                {'type': 'image', 'path': str(tmp_path / 'missing.png'), 'sha256': '0' * 64},
            ]}],
            tmp_path,
        )


def test_round15_p1_regressions(tmp_path: Path) -> None:
    from ix.serve.vllm_worker import prepare_messages

    # P1-1: type='null' and nullable oneOf / anyOf schemas validate strictly
    assert validate(None, {'type': 'null'}) is None
    with pytest.raises(ValueError, match='expected null'):
        validate('bad', {'type': 'null'})
    nullable_oneof = {'oneOf': [{'type': 'integer'}, {'type': 'null'}]}
    assert validate(42, nullable_oneof) == 42
    assert validate(None, nullable_oneof) is None
    with pytest.raises(ValueError, match='matched 0 oneOf'):
        validate('str', nullable_oneof)

    # P1-9: sparse head with fewer than top_k_head positive intervals preserves positive tail scores
    grid = np.array([[0, 10], [20, 30], [40, 50], [60, 70]], dtype=np.int64)
    q = np.zeros((4, 2), dtype=np.float64)
    q[0, 0] = 0.9
    q[1, 1] = 0.5
    q[2, 1] = 0.4
    out = decode_power_or_two_stage(grid, q, mode='two_stage_excl', budget=4, top_k_head=4)
    assert len(out) >= 2 and all(r['score'] > 0.0 for r in out)

    # P1-6: non-dict content part raises ValueError (HTTP 400), never AttributeError (HTTP 500)
    with pytest.raises(ValueError, match='invalid_content_part'):
        prepare_messages([{'role': 'user', 'content': ['bad-part']}], tmp_path)
