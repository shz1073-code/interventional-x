"""Six-class metrics and deterministic video-cluster bootstrap confidence intervals."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MetricConfig:
    classes: int = 6
    bootstrap_samples: int = 1000
    seed: int = 20261207


def from_confusion(matrix: np.ndarray) -> dict[str, Any]:
    true_positive = matrix.diagonal().astype(float)
    precision = true_positive / np.maximum(matrix.sum(0), 1)
    recall = true_positive / np.maximum(matrix.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    return {'macro_f1': float(f1.mean()), 'balanced_accuracy': float(recall.mean()),
            'accuracy': float(true_positive.sum() / max(matrix.sum(), 1)),
            'precision': precision.tolist(), 'recall': recall.tolist(), 'f1': f1.tolist(),
            'confusion_matrix': matrix.astype(int).tolist(),
            'prediction_distribution': matrix.sum(0).astype(int).tolist(),
            'prediction_proportions': (matrix.sum(0) / max(matrix.sum(), 1)).tolist(),
            'support': matrix.sum(1).astype(int).tolist(), 'count': int(matrix.sum())}


def score(y: np.ndarray, prediction: np.ndarray, videos: np.ndarray,
          config: MetricConfig = MetricConfig()) -> dict[str, Any]:
    assert y.shape == prediction.shape == videos.shape and len(y) > 0
    assert np.all((y >= 0) & (y < config.classes))
    assert np.all((prediction >= 0) & (prediction < config.classes))
    unique = np.unique(videos)
    clusters = np.stack([np.bincount(
        y[videos == video] * config.classes + prediction[videos == video],
        minlength=config.classes**2
    ).reshape(config.classes, config.classes) for video in unique])
    result = from_confusion(clusters.sum(0))
    generator = np.random.default_rng(config.seed)
    values = []
    for _ in range(config.bootstrap_samples):
        indices = generator.integers(0, len(unique), len(unique))
        values.append(from_confusion(clusters[indices].sum(0))['macro_f1'])
    result.update(macro_f1_ci95=np.percentile(values, [2.5, 97.5]).tolist(),
                  bootstrap_unit='video_id', bootstrap_samples=config.bootstrap_samples,
                  videos=len(unique), classes_fixed=list(range(config.classes)))
    present = set(y.tolist())
    result['supported_classes'] = sorted(present)
    result['missing_classes'] = sorted(set(range(config.classes)) - present)
    return result


def evaluate(y: np.ndarray, prediction: np.ndarray, videos: np.ndarray,
             lengths: np.ndarray) -> dict[str, Any]:
    result = score(y, prediction, videos)
    buckets = {'under16': lengths < 16, '16to64': (lengths >= 16) & (lengths <= 64),
               'over64': lengths > 64}
    result['length_buckets'] = {
        name: score(y[mask], prediction[mask], videos[mask]) if mask.any() else {'count': 0}
        for name, mask in buckets.items()
    }
    return result
