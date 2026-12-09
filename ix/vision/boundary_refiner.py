"""Multi-scale waterfall proposal decoding with outer-inner contrast and feature boundary snap."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ix.vision.temporal_localization import soft_nms


@dataclass(frozen=True)
class BoundaryRefinerConfig:
    step: int = 8
    window_cells: int = 8
    thresholds: tuple[float, ...] = (0.20, 0.35, 0.50, 0.65)
    edge_scales: tuple[float, ...] = (0.25, 0.50)
    smoothing: int = 3
    merge_gap: int = 0
    contrast_weight: float = 0.25
    snap_radius_cells: int = 2
    feature_snap_weight: float = 0.4
    soft_nms_sigma: float = 0.7
    max_proposals_per_class: int = 40
    require_argmax: bool = True

    def __post_init__(self) -> None:
        if self.step < 1 or self.window_cells < 2:
            raise ValueError('invalid_refiner_window')
        if not self.thresholds or any(not 0 < t < 1 for t in self.thresholds):
            raise ValueError('invalid_refiner_thresholds')
        if not self.edge_scales or any(s <= 0 or s > 1.5 for s in self.edge_scales):
            raise ValueError('invalid_edge_scales')
        if self.smoothing < 1 or self.merge_gap < 0 or self.snap_radius_cells < 0:
            raise ValueError('invalid_refiner_radii')
        if self.soft_nms_sigma <= 0 or self.max_proposals_per_class < 1:
            raise ValueError('invalid_refiner_nms_limits')


def feature_change_curve(features: np.ndarray) -> np.ndarray:
    """Compute stride-level cosine dissimilarity curve (length T) from (T, D) vision embeddings."""
    if features.ndim != 2 or len(features) == 0:
        raise ValueError('2d_vision_features_required')
    if len(features) == 1:
        return np.zeros(1, dtype='float32')
    norms = np.maximum(np.linalg.norm(features.astype('float32'), axis=1, keepdims=True), 1e-12)
    unit = features.astype('float32') / norms
    cosine = np.sum(unit[1:] * unit[:-1], axis=1)
    diff = np.clip(1.0 - cosine, 0.0, 2.0)
    curve = np.zeros(len(features), dtype='float32')
    curve[1:] = diff
    scale = float(np.percentile(diff, 95)) if len(diff) else 1.0
    if scale > 1e-8:
        curve /= scale
    return np.clip(curve, 0.0, 2.0)


def _smooth_scores(probabilities: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return probabilities.copy()
    radius = width // 2
    return np.stack([
        probabilities[max(0, i - radius):i + radius + 1].mean(0)
        for i in range(len(probabilities))
    ])


def _snap_index(idx: int, signal: np.ndarray, radius: int, lo: int, hi: int) -> int:
    if radius <= 0 or len(signal) == 0:
        return idx
    left = max(lo, idx - radius)
    right = min(hi, idx + radius)
    if left > right:
        return idx
    offset = int(np.argmax(signal[left:right + 1]))
    return left + offset


def decode_boundary_aware(
    video: str,
    centers: np.ndarray,
    probabilities: np.ndarray,
    bounds: tuple[int, int],
    config: BoundaryRefinerConfig = BoundaryRefinerConfig(),
    observable: np.ndarray | None = None,
    feature_changes: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Decode multi-scale proposals with outer-inner contrast scoring and boundary snapping."""
    if probabilities.ndim != 2 or len(centers) == 0 or len(centers) != len(probabilities):
        raise ValueError('aligned_probabilities_required')
    num_classes = probabilities.shape[1] - 1
    raw = probabilities.astype('float32', copy=True)
    if observable is not None:
        raw[~observable, :num_classes] = 0.0
    smoothed = _smooth_scores(raw, config.smoothing)
    if observable is not None:
        smoothed[~observable, :num_classes] = 0.0

    # Align optional feature change signal to window count
    feat_sig = np.zeros(len(centers), dtype='float32')
    if feature_changes is not None and len(feature_changes) > 0:
        usable = min(len(centers), len(feature_changes))
        feat_sig[:usable] = feature_changes[:usable]

    half_window = config.step * config.window_cells / 2.0
    all_proposals: list[dict[str, Any]] = []
    n_cells = len(centers)

    for label in range(num_classes):
        class_raw = raw[:, label]
        class_sm = smoothed[:, label]
        prob_grad = np.zeros(n_cells, dtype='float32')
        if n_cells > 1:
            prob_grad[1:] = np.abs(np.diff(class_raw))
            g_scale = float(np.percentile(prob_grad, 95))
            if g_scale > 1e-8:
                prob_grad = np.clip(prob_grad / g_scale, 0.0, 2.0)
        boundary_signal = (1.0 - config.feature_snap_weight) * prob_grad + \
            config.feature_snap_weight * feat_sig

        class_candidates: list[dict[str, Any]] = []
        seen_spans: dict[tuple[int, int], dict[str, Any]] = {}
        dominant = smoothed.argmax(1)
        for threshold in config.thresholds:
            active = class_sm >= threshold
            if config.require_argmax:
                active = active & (dominant == label)
            indices = np.flatnonzero(active)
            if not len(indices):
                continue
            groups = np.split(indices, np.where(np.diff(indices) > config.merge_gap + 1)[0] + 1)
            for group in groups:
                if not len(group):
                    continue
                g_start = int(group[0])
                g_stop = int(group[-1])
                s_idx = _snap_index(g_start, boundary_signal, config.snap_radius_cells,
                                    0, g_stop)
                e_idx = _snap_index(g_stop, boundary_signal, config.snap_radius_cells,
                                    s_idx, n_cells - 1)
                inside = class_raw[s_idx:e_idx + 1]
                inside_mean = float(inside.mean())
                inside_peak = float(inside.max())
                outer_left = class_raw[max(0, s_idx - 2):s_idx]
                outer_right = class_raw[e_idx + 1:min(n_cells, e_idx + 3)]
                outer = np.concatenate([outer_left, outer_right])
                outer_mean = float(outer.mean()) if len(outer) else 0.0
                contrast = max(0.0, inside_mean - config.contrast_weight * outer_mean)
                base_score = float(np.sqrt(max(1e-9, inside_peak * max(inside_mean, contrast))))
                for edge_scale in config.edge_scales:
                    margin = half_window * edge_scale
                    start_f = max(bounds[0], int(round(float(centers[s_idx]) - margin)))
                    stop_f = min(bounds[1], int(round(float(centers[e_idx]) + margin)))
                    if stop_f <= start_f:
                        continue
                    key = (start_f, stop_f)
                    row = {
                        'video_id': video,
                        'label': label,
                        'start': start_f,
                        'stop': stop_f,
                        'score': base_score,
                    }
                    if key not in seen_spans or row['score'] > seen_spans[key]['score']:
                        seen_spans[key] = row
        class_candidates = list(seen_spans.values())
        suppressed = soft_nms(class_candidates, config.soft_nms_sigma)
        all_proposals.extend(suppressed[:config.max_proposals_per_class])
    return all_proposals


def refiner_summary(config: BoundaryRefinerConfig) -> dict[str, Any]:
    return asdict(config)
