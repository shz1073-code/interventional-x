"""Frozen-feature temporal proposals with explicit inclusive frame coordinates."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class LocalizationConfig:
    step: int = 8
    window_cells: int = 8
    hop_cells: int = 1
    threshold: float = 0.4
    smoothing: int = 3
    merge_gap: int = 0
    soft_nms_sigma: float = 0.5
    frozen_threshold: float = 0.05

    def __post_init__(self) -> None:
        if self.step < 1 or self.window_cells != 8 or self.hop_cells < 1:
            raise ValueError('invalid_frozen_head_sampling')
        if not 0 < self.threshold < 1 or self.smoothing < 1 or self.merge_gap < 0:
            raise ValueError('invalid_localization_parameters')
        if self.soft_nms_sigma <= 0:
            raise ValueError('invalid_soft_nms_sigma')


def temporal_iou(left: dict[str, Any], right: dict[str, Any]) -> float:
    overlap = max(0, min(left['stop'], right['stop']) - max(left['start'], right['start']) + 1)
    union = max(left['stop'], right['stop']) - min(left['start'], right['start']) + 1
    return overlap / union


def window_features(features: np.ndarray) -> np.ndarray:
    if features.shape != (8, 2560) or not np.isfinite(features).all():
        raise ValueError('eight_finite_merger_vectors_required')
    value = features.astype('float32')
    value /= np.maximum(np.linalg.norm(value, axis=1, keepdims=True), 1e-12)
    changes = np.diff(value, axis=0)
    return np.concatenate([value.mean(0), value.std(0), value[-1] - value[0],
                           np.abs(changes).mean(0), changes.mean(0)])


def soft_nms(proposals: list[dict[str, Any]], sigma: float) -> list[dict[str, Any]]:
    pending = [dict(row) for row in proposals]
    selected = []
    while pending:
        best = max(range(len(pending)), key=lambda index: pending[index]['score'])
        current = pending.pop(best)
        selected.append(current)
        for row in pending:
            if row['label'] == current['label']:
                row['score'] *= float(np.exp(-temporal_iou(row, current)**2 / sigma))
        pending = [row for row in pending if row['score'] >= 0.001]
    return selected


def proposals(video: str, centers: np.ndarray, probabilities: np.ndarray,
              bounds: tuple[int, int], config: LocalizationConfig,
              observable: np.ndarray | None = None, smooth: bool = False
              ) -> list[dict[str, Any]]:
    if probabilities.shape != (len(centers), 6) or len(centers) == 0:
        raise ValueError('aligned_six_class_probabilities_required')
    scores = probabilities.copy()
    if smooth and config.smoothing > 1:
        radius = config.smoothing // 2
        scores = np.stack([scores[max(0, i - radius):i + radius + 1].mean(0)
                           for i in range(len(scores))])
    if smooth and observable is not None:
        scores[~observable, :5] = 0
    result = []
    half_window = config.step * config.window_cells / 2
    for label in range(5):
        active = (scores[:, label] >= config.threshold) & (scores.argmax(1) == label)
        indices = np.flatnonzero(active)
        groups = np.split(indices, np.where(np.diff(indices) > config.merge_gap + 1)[0] + 1)
        for group in groups:
            if not len(group):
                continue
            result.append({'video_id': video, 'label': label,
                'start': max(bounds[0], int(centers[group[0]] - half_window)),
                'stop': min(bounds[1], int(centers[group[-1]] + half_window)),
                'score': float(scores[group, label].max())})
    return soft_nms(result, config.soft_nms_sigma) if smooth else result


class TemporalLocator:
    """Inject a feature cache and scorer; no model or source labels loaded implicitly."""
    def __init__(self, load: Callable[[dict[str, Any]], dict[str, Any]],
                 config: LocalizationConfig) -> None:
        self.load = load
        self.config = config

    def __call__(self, record: dict[str, Any]) -> dict[str, Any]:
        cached = self.load(record)
        required = {'video_id', 'centers', 'probabilities', 'bounds', 'observable'}
        if not required <= cached.keys() or cached['video_id'] != record['video_id']:
            raise ValueError('localizer_cache_identity_mismatch')
        rows = proposals(cached['video_id'], np.asarray(cached['centers']),
            np.asarray(cached['probabilities']), tuple(cached['bounds']), self.config,
            np.asarray(cached['observable'], dtype=bool), smooth=True)
        return {'status': 'completed', 'case_id': record['case_id'], 'candidates': rows,
                'coordinate_system': 'absolute_source_frame_inclusive',
                'class_names': [f'class_{index}' for index in range(5)],
                'config': asdict(self.config), 'candidate_semantics': 'unconfirmed_proposal'}
