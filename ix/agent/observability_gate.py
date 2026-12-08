"""Model-free physical pixel observability gate on all 16 sampled frames (120 pairs)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any

import numpy as np

from ix.config.schema import ObservabilityConfig


def pixel_statistics(images: list[np.ndarray]) -> dict[str, Any]:
    if len(images) != 16 or any(image.shape != images[0].shape for image in images):
        raise ValueError('gate_requires_16_equal_shape_frames')
    distances = [float(np.abs(first.astype(np.int16) - second.astype(np.int16)).mean())
                 for first, second in combinations(images, 2)]
    maximum = max(distances)
    end = float(np.abs(images[0].astype(np.int16) - images[-1].astype(np.int16)).mean())
    return {'max_pair_mad': maximum, 'end_mad': end,
            'max_pair_mad_normalized_0_1': maximum / 255.0,
            'all_sample_pixels_identical': maximum == 0.0,
            'pairs_checked': len(distances), 'effective_pixels': int(images[0].size)}


@dataclass(frozen=True)
class ObservabilityReport:
    status: str
    bucket: str
    max_pair_mad: float
    end_mad: float
    pairs_checked: int
    all_sample_pixels_identical: bool
    rule_code: str
    message: str
    units: str = 'raw 8-bit grayscale MAD, fixed FOV, no resize'

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ObservabilityGate:
    def __init__(self, config: ObservabilityConfig = ObservabilityConfig()) -> None:
        self.config = config

    def check(self, images: list[np.ndarray]) -> ObservabilityReport:
        if len(images) != 16 or any(image.dtype != np.uint8 or image.ndim != 2 for image in images):
            raise ValueError('gate_requires_16_raw_grayscale_frames')
        stats = pixel_statistics(images)
        maximum = stats['max_pair_mad']
        bucket = 'exact_frozen' if maximum < self.config.exact_threshold else \
            'near_frozen' if maximum < self.config.near_threshold else 'observable'
        insufficient = bucket != 'observable'
        status = 'insufficient_temporal_evidence' if insufficient else 'observable'
        return ObservabilityReport(
            status, bucket, maximum, stats['end_mad'], stats['pairs_checked'],
            stats['all_sample_pixels_identical'],
            'TEMPORAL_EVIDENCE_LOW' if insufficient else 'PIXEL_CHANGE_PRESENT',
            '采样画面缺少可确认的时序变化，请检查连续采集或扩大帧窗。'
            if insufficient else
            '采样画面存在像素变化，仍需观察器械相对背景的变化。',
        )
