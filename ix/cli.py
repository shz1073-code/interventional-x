"""One-command pure-CPU walkthrough for Interventional-X."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from ix.agent.observability_gate import ObservabilityGate
from ix.data_platform.catalog import DatasetCatalog
from ix.data_platform.flywheel import BadcaseFlywheel, FlywheelConfig
from ix.eval_platform.ledger import RunLedger
from ix.eval_platform.portal import export_dual_platform_portal
from ix.eval_platform.release_gate import GatePolicy, GateRule, ReleaseGate
from ix.train.temporal_detector import (
    build_video_sequence, decode_pyramid_proposals, encode_pyramid_targets
)


def run_demo(out_dir: Path | None = None) -> dict[str, object]:
    work = out_dir if out_dir is not None else Path(tempfile.mkdtemp(prefix='ix_demo_'))
    work.mkdir(parents=True, exist_ok=True)

    # 1. Physical pixel observability gate (120-pair raw grayscale MAD)
    gate = ObservabilityGate()
    frozen = [np.full((32, 32), 90, dtype=np.uint8) for _ in range(16)]
    moving = [np.full((32, 32), 40 + i * 7, dtype=np.uint8) for i in range(16)]
    obs_frozen = gate.check(frozen)
    obs_moving = gate.check(moving)

    # 2. Rig-centered sequence + ActionFormer-lite multi-scale decode
    rng = np.random.default_rng(42)
    raw_seq = rng.normal(0.0, 1.0, size=(40, 32)).astype('float32')
    centered = build_video_sequence(raw_seq)
    starts = np.arange(40, dtype='int64') * 8
    gt = [{'video_id': 'demo_video', 'label': 1, 'start': 80, 'stop': 152}]
    targets = encode_pyramid_targets(starts, gt, num_classes=5)
    proposals = decode_pyramid_proposals(
        'demo_video', (0, 320), starts,
        [(t['cls'], t['reg'], t['centerness']) for t in targets],
        score_threshold=0.5, centerness_power=0.5, nms_sigma=0.5,
        observable_cells=np.ones(40, dtype=bool),
    )

    # 3. Data catalog, contamination-safe flywheel, run ledger & release gate
    catalog = DatasetCatalog(work / 'catalog.sqlite')
    catalog.register('raw_split@v1', 'raw_split', 'a' * 64, 5176, frozen=True)
    catalog.register('video_features@v1', 'feature_store', 'b' * 64, 192,
                     frozen=True, parent_ids=('raw_split@v1',))
    ledger = RunLedger(work / 'ledger.sqlite')
    base = ledger.record_run(
        'sliding_baseline', 'long_video_det', 'c' * 64, 'Sliding-H1',
        {'mAP_0.3': 0.1543, 'mAP_0.5': 0.0477}, is_baseline=True,
    )
    cand = ledger.record_run(
        'actionformer_lite', 'long_video_det', 'c' * 64, 'ActionFormer-lite',
        {'mAP_0.3': 0.2409, 'mAP_0.5': 0.1035},
    )
    decision = ReleaseGate(GatePolicy('det_promotion', 'long_video_det', (
        GateRule('mAP_0.3', 'higher_is_better', require_improvement=True),
        GateRule('mAP_0.5', 'higher_is_better', min_value=0.08, require_improvement=True),
    ))).evaluate(cand, base)

    fw = BadcaseFlywheel(FlywheelConfig(frozen_sample_ids=frozenset({'frozen-test-1'})))
    fw.ingest_rows('demo', [
        {'id': 'frozen-test-1', 'passed': False, 'question': 'Held-out test item',
         'failure_codes': ['ROUTING_MISMATCH']},
        {'id': 'dev-sample-1', 'passed': False, 'question': 'Dev triage item',
         'failure_codes': ['KNOWLEDGE_EMPTY_OR_FAILED']},
    ])
    fw_meta = fw.export(work / 'flywheel')
    portal = export_dual_platform_portal(
        work / 'portal.html', 'Interventional-X Local Demo Portal',
        catalog.list_assets(), catalog.export_mermaid_dag(),
        ledger.list_runs(), [decision], fw_meta,
    )
    return {
        'observability_gate': {
            'frozen_clip': obs_frozen.bucket,
            'moving_clip': obs_moving.status,
        },
        'rig_centered_shape': list(centered.shape),
        'decoded_proposals': len(proposals),
        'release_gate_verdict': decision.verdict,
        'flywheel_quarantined_test_items': fw_meta['quarantined_eval_only_count'],
        'portal_html': str(portal),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='ix', description='Interventional-X CLI')
    sub = parser.add_subparsers(dest='cmd', required=True)
    demo_cmd = sub.add_parser('demo', help='Run offline CPU walkthrough and export HTML portal')
    demo_cmd.add_argument('--output', type=Path, default=None)
    args = parser.parse_args(argv)
    if args.cmd == 'demo':
        print(json.dumps(run_demo(args.output), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
