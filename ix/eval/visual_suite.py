"""Read-only P0-2 replay: no fitting, inference, or replacement of locked predictions."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ix.eval.harness import append_row
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256


def evaluate(suite: dict[str, Any], profile: dict[str, Any], output: Path) -> None:
    import numpy as np
    from ix.eval.action_metrics import evaluate as action_metrics

    predictions = {}
    receipts = {}
    for protocol, source in profile['prediction_files'].items():
        path = ROOT / source['path']
        if sha256(path) != source['sha256']:
            raise ValueError('frozen_prediction_file_changed')
        value = read_json(path)
        if value['inference_attempts'] != 1:
            raise ValueError('prediction_not_single_pass')
        predictions[protocol] = dict(zip(value['sample_ids'], value['predictions']))
        receipts[protocol] = {'path': str(path), 'sha256': sha256(path),
                              'inference_attempts': value['inference_attempts']}
    rows = []
    for sample in suite['samples']:
        protocol = 'cluster' if sample['denominator'] == 'cluster_test' else 'official'
        predicted = predictions[protocol][sample['sample_id']]
        row = {**sample, 'kind': 'visual', 'prediction': predicted,
               'correct': predicted == sample['label'], 'score': int(predicted == sample['label']),
               'failure_codes': [] if predicted == sample['label'] else ['WRONG_CLASS'],
               'raw_input': sample, 'routes': [], 'tool_trace': [], 'guard_codes': [],
               'latency_ms': None, 'tokens': None, 'inference_performed': False}
        rows.append(row)
        append_row(output, row)
    detailed = {}
    for denominator in sorted({row['denominator'] for row in rows}):
        selected = [row for row in rows if row['denominator'] == denominator]
        detailed[denominator] = action_metrics(
            np.array([r['label'] for r in selected]),
            np.array([r['prediction'] for r in selected]),
            np.array([r['video_id'] for r in selected]),
            np.array([r['length'] for r in selected]))
    atomic_json(output / 'detailed_metrics.json', {'metrics': detailed, 'sources': receipts,
        'latency_note': 'Cached replay has no new inference latency or token consumption.'})
