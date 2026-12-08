"""Paired video-cluster uncertainty for locked prediction comparisons."""
from __future__ import annotations

from typing import Any

import numpy as np

from ix.eval.action_metrics import MetricConfig, from_confusion


def paired_delta(labels: np.ndarray, first: np.ndarray, second: np.ndarray,
                  videos: np.ndarray, config: MetricConfig = MetricConfig()) -> dict[str, Any]:
    """Return second minus first, resampling the same video IDs for both systems."""
    assert labels.shape == first.shape == second.shape == videos.shape
    unique = np.unique(videos)
    assert len(unique) > 0
    matrices = []
    for prediction in (first, second):
        matrices.append(np.stack([np.bincount(
            labels[videos == video] * 6 + prediction[videos == video], minlength=36
        ).reshape(6, 6) for video in unique]))
    difference = (from_confusion(matrices[1].sum(0))['macro_f1'] -
                  from_confusion(matrices[0].sum(0))['macro_f1'])
    generator = np.random.default_rng(config.seed)
    deltas = []
    for _ in range(config.bootstrap_samples):
        indices = generator.integers(0, len(unique), len(unique))
        deltas.append(from_confusion(matrices[1][indices].sum(0))['macro_f1'] -
                      from_confusion(matrices[0][indices].sum(0))['macro_f1'])
    return {'macro_f1_delta': difference,
            'delta_ci95': np.percentile(deltas, [2.5, 97.5]).tolist(),
            'bootstrap_unit': 'paired_video_id', 'bootstrap_samples': config.bootstrap_samples,
            'count': len(labels), 'videos': len(unique)}
