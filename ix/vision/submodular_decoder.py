"""Thin compatibility wrapper delegating 2-threshold submodular ops to rational_interval_ops."""
from __future__ import annotations

import numpy as np

from ix.vision.rational_interval_ops import (
    RationalIndex,
    build_rational_index,
    multi_threshold_submodular_decode,
    project_intensity,
)

IntervalRangeIndex = RationalIndex


def build_interval_index(
    grid: np.ndarray,
    queries: np.ndarray,
    tau: float,
) -> IntervalRangeIndex:
    """Build exact 1D half-open interval range index for tIoU(p, h) >= tau (tau in {0.5, 0.7})."""
    if tau not in (0.5, 0.7):
        raise ValueError('supported thresholds are 0.5 and 0.7')
    return build_rational_index(grid, queries, round(10 * tau), 10)


def submodular_facility_location_decode(
    grid: np.ndarray,
    quality: np.ndarray,
    *,
    budget: int = 60,
    weights: tuple[float, float] = (0.75, 0.25),
    intensity: np.ndarray | None = None,
) -> list[tuple[int, float]]:
    """Exact CELF lazy greedy decoder for 2-threshold Quality-Anchored Facility-Location."""
    return multi_threshold_submodular_decode(
        grid,
        quality,
        budget=budget,
        thresholds=(0.5, 0.7),
        weights=weights,
        intensity=intensity,
    )


__all__ = [
    'IntervalRangeIndex',
    'build_interval_index',
    'project_intensity',
    'submodular_facility_location_decode',
]
