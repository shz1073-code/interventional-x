"""Tests for exact rational-threshold 1D projection, 3-thresh submodular & matroid matching."""
from __future__ import annotations

import numpy as np

from ix.vision.rational_interval_ops import (
    build_rational_index,
    max_matching_cardinality,
    multi_threshold_submodular_decode,
    project_intensity,
    transpose_intensity,
)


def _tiou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = np.maximum(
        0, np.minimum(a[:, None, 1], b[None, :, 1]) - np.maximum(a[:, None, 0], b[None, :, 0])
    )
    union = (a[:, 1] - a[:, 0])[:, None] + (b[:, 1] - b[:, 0])[None, :] - inter
    return inter / np.maximum(union, 1e-12)


def test_rational_projection_and_adjoint_exact_for_03_05_07() -> None:
    rng = np.random.default_rng(7)
    grid = np.unique(
        np.array([[i, min(36, i + d)] for i in range(0, 32, 2) for d in (4, 6, 8, 12, 16)]),
        axis=0,
    )
    lam = rng.uniform(0.0, 2.0, size=(len(grid), 2))
    grad = rng.normal(size=(len(grid), 2))
    iou = _tiou(grid, grid)
    for num, den in ((3, 10), (1, 2), (7, 10), (2, 7)):
        idx = build_rational_index(grid, grid, num, den)
        fast = project_intensity(lam, idx)
        brute = (iou >= (num / den) - 1e-12).astype(np.float64) @ lam
        assert np.max(np.abs(fast - brute)) < 1e-12
        adj = transpose_intensity(grad, idx)
        assert np.isclose(float(np.sum(fast * grad)), float(np.sum(lam * adj)), atol=1e-11)


def test_three_threshold_submodular_anchoring_and_scale_invariance() -> None:
    rng = np.random.default_rng(19)
    grid = np.unique(
        np.array([[i, min(28, i + d)] for i in range(0, 24, 2) for d in (4, 6, 8, 12)]),
        axis=0,
    )
    q = rng.uniform(0.05, 0.95, size=len(grid))
    lam = rng.uniform(0.1, 3.0, size=len(grid))
    s1 = multi_threshold_submodular_decode(grid, q, budget=6, intensity=lam)
    s2 = multi_threshold_submodular_decode(grid, q, budget=6, intensity=lam * 1e4)
    assert s1[0][0] == int(np.argmax(q))
    assert np.isclose(s1[0][1], float(q.max()), atol=1e-12)
    assert [i for i, _ in s1] == [i for i, _ in s2]


def test_transversal_matroid_max_matching_vs_greedy_counterexample() -> None:
    # Classic counterexample where max matching = 2, while score-ordered greedy AP gets 1
    gts = np.array([[0, 10], [8, 18]], dtype=np.int64)
    # p0 overlaps BOTH gts >= 0.5 ([4, 14] has IoU 6/14=0.43; use [2, 12] & [8, 18])
    gts = np.array([[0, 10], [5, 15]], dtype=np.int64)
    preds = np.array([[3, 13], [0, 9]], dtype=np.int64)
    # p0=[3,13] matches both gt0 (IoU=7/13=0.54) and gt1 (IoU=8/12=0.67); p1=[0,9] matches only gt0
    assert max_matching_cardinality(preds, gts, tau=0.5) == 2
