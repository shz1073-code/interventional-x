"""Tests for exact 1D interval-range projection and Quality-Anchored Submodular Decoder."""
from __future__ import annotations

import numpy as np

from ix.vision.submodular_decoder import (
    build_interval_index,
    project_intensity,
    submodular_facility_location_decode,
)


def _tiou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = np.maximum(
        0, np.minimum(a[:, None, 1], b[None, :, 1]) - np.maximum(a[:, None, 0], b[None, :, 0])
    )
    union = (a[:, 1] - a[:, 0])[:, None] + (b[:, 1] - b[:, 0])[None, :] - inter
    return inter / np.maximum(union, 1e-12)


def test_exact_1d_interval_range_projection_matches_brute_force() -> None:
    rng = np.random.default_rng(11)
    grid = np.unique(
        np.array([[i, min(40, i + d)] for i in range(0, 36, 2) for d in (4, 6, 8, 12, 16)]),
        axis=0,
    )
    lam = rng.uniform(0.0, 2.0, size=(len(grid), 3))
    iou = _tiou_matrix(grid, grid)
    for tau in (0.5, 0.7):
        idx = build_interval_index(grid, grid, tau)
        fast = project_intensity(lam, idx)
        brute = (iou >= tau).astype(np.float64) @ lam
        assert np.max(np.abs(fast - brute)) < 1e-12


def test_submodular_decoder_anchoring_scale_invariance_and_brute_force_match() -> None:
    rng = np.random.default_rng(23)
    grid = np.unique(
        np.array([[i, min(28, i + d)] for i in range(0, 24, 2) for d in (4, 6, 8, 12)]),
        axis=0,
    )
    q = rng.uniform(0.05, 0.95, size=len(grid))
    lam = rng.uniform(0.1, 3.0, size=len(grid))

    # 1. Quality anchoring: first pick has score exactly equal to max(q)
    sel = submodular_facility_location_decode(grid, q, budget=8, intensity=lam)
    assert sel[0][0] == int(np.argmax(q))
    assert abs(sel[0][1] - float(q.max())) < 1e-12

    # 2. Exact multiplicative scale invariance across 8 orders of magnitude
    sel_small = submodular_facility_location_decode(grid, q, budget=8, intensity=lam * 1e-4)
    sel_large = submodular_facility_location_decode(grid, q, budget=8, intensity=lam * 1e4)
    assert [i for i, _ in sel] == [i for i, _ in sel_small] == [i for i, _ in sel_large]
    diff_scale = np.abs(np.array([s for _, s in sel]) - np.array([s for _, s in sel_small]))
    assert np.max(diff_scale) < 1e-11

    # 3. Exact agreement with brute-force greedy evaluation
    iou = _tiou_matrix(grid, grid)
    k05 = (iou >= 0.5).astype(np.float64)
    k07 = (iou >= 0.7).astype(np.float64)
    a05 = 0.75 * k05 * lam[None, :]
    a07 = 0.25 * k07 * lam[None, :]
    mass = a05.sum(axis=1) + a07.sum(axis=1)
    e05 = (q / mass)[:, None] * a05
    e07 = (q / mass)[:, None] * a07
    m05 = np.zeros(len(grid))
    m07 = np.zeros(len(grid))
    used = set()
    brute_sel = []
    for _ in range(8):
        g05 = np.maximum(0.0, e05 - m05[None, :]).sum(1)
        g07 = np.maximum(0.0, e07 - m07[None, :]).sum(1)
        gains = g05 + g07
        for u in used:
            gains[u] = -1.0
        best = int(np.argmax(gains))
        used.add(best)
        brute_sel.append((best, float(gains[best])))
        m05 = np.maximum(m05, e05[best])
        m07 = np.maximum(m07, e07[best])
    assert [i for i, _ in sel] == [i for i, _ in brute_sel]
    diff_brute = np.abs(np.array([s for _, s in sel]) - np.array([s for _, s in brute_sel]))
    assert np.max(diff_brute) < 1e-12
