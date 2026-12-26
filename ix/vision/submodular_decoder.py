"""Zero-hyperparameter Quality-Anchored Submodular Facility-Location temporal decoder."""
from __future__ import annotations

from dataclasses import dataclass
import heapq

import numpy as np


@dataclass(frozen=True)
class IntervalRangeIndex:
    """Compressed exact 1D tIoU threshold incidence via sorted duration-group prefix ranges."""

    size: int
    order: np.ndarray
    query: np.ndarray
    start: np.ndarray
    end: np.ndarray


def build_interval_index(
    grid: np.ndarray,
    queries: np.ndarray,
    tau: float,
) -> IntervalRangeIndex:
    """Build exact 1D half-open interval range index for tIoU(p, h) >= tau (tau in {0.5, 0.7})."""
    if tau not in (0.5, 0.7):
        raise ValueError('supported thresholds are 0.5 and 0.7')
    n = round(10 * tau)
    x, y = np.asarray(queries, dtype=np.int64).T
    l, r = np.asarray(grid, dtype=np.int64).T
    a, d = y - x, r - l
    if (a <= 0).any() or (d <= 0).any():
        raise ValueError('half-open intervals must satisfy start < end')

    order: list[np.ndarray] = []
    rows: list[np.ndarray] = []
    offset = 0

    def _add(ids: np.ndarray, first: np.ndarray, last: np.ndarray) -> None:
        nonlocal offset
        valid = np.flatnonzero(last > first)
        rows.append(np.stack([valid, first[valid] + offset, last[valid] + offset]))
        order.append(ids)
        offset += len(ids)

    if len(grid):
        low, high = int(l.min()), int(r.max())
        families = ((l == low, x - low), ((r == high) & (l != low), high - y))
        for mask, gap in families:
            ids = np.flatnonzero(mask)
            ids = ids[np.argsort(d[ids])]
            inside = a + np.minimum(gap, 0)
            first = np.searchsorted(10 * d[ids], (10 + n) * gap.clip(min=0) + n * a)
            last = np.searchsorted(n * d[ids], (10 + n) * inside - n * a, side='right')
            _add(ids, first, last)
        inner = (l != low) & (r != high)
        for width in np.unique(d[inner]):
            ids = np.flatnonzero(inner & (d == width))
            ids = ids[np.argsort(l[ids])]
            m = (n * (a + width) + 9 + n) // (10 + n)
            first = np.searchsorted(l[ids], x + m - width)
            last = np.searchsorted(l[ids], y - m, side='right')
            _add(ids, first, np.where(m <= np.minimum(a, width), last, first))

    flat = np.concatenate(order) if order else np.empty(0, dtype=np.int32)
    parts = np.concatenate(rows, axis=1) if rows else np.empty((3, 0), dtype=np.int32)
    return IntervalRangeIndex(
        len(x), flat.astype(np.int32), parts[0].astype(np.int32),
        parts[1].astype(np.int32), parts[2].astype(np.int32),
    )


def project_intensity(lam: np.ndarray, index: IntervalRangeIndex) -> np.ndarray:
    """Exact prefix-sum projection K_tau @ lam without materializing a dense incidence matrix."""
    arr = np.asarray(lam, dtype=np.float64)
    if len(arr) != len(index.order):
        raise ValueError('intensity length mismatch')
    shape = (index.size, *arr.shape[1:])
    prefix = np.zeros((len(arr) + 1, *shape[1:]), dtype=np.float64)
    np.cumsum(arr[index.order], axis=0, out=prefix[1:])
    result = np.zeros(shape, dtype=np.float64)
    np.add.at(result, index.query, prefix[index.end] - prefix[index.start])
    return result


def submodular_facility_location_decode(
    grid: np.ndarray,
    quality: np.ndarray,
    *,
    budget: int = 60,
    weights: tuple[float, float] = (0.75, 0.25),
    intensity: np.ndarray | None = None,
) -> list[tuple[int, float]]:
    """Exact CELF lazy greedy decoder for Quality-Anchored Submodular Facility-Location Coverage.

    Maximizes F(S) = sum_{tau, h} max_{p in S} (q_p * pi_{p, tau, h}) where pi_{p, tau, h}
    is the normalized threshold neighborhood support of candidate p. Guarantees:
      1. Exact quality anchoring: F({p}) = q_p.
      2. Exact multiplicative scale invariance: intensity -> c * intensity leaves F(S) unchanged.
      3. Monotone submodularity: (1 - 1/e) greedy guarantee and exact CELF lazy upper bounds.
    """
    boxes = np.asarray(grid, dtype=np.int64)
    q = np.asarray(quality, dtype=np.float64)
    n = len(boxes)
    if n == 0 or budget <= 0:
        return []
    lam = np.ones(n, dtype=np.float64) if intensity is None else np.asarray(intensity, np.float64)

    maps = [build_interval_index(boxes, boxes, tau) for tau in (0.5, 0.7)]
    lam_ord = [lam[idx.order] for idx in maps]
    # Group range slices per candidate for fast O(ranges) lazy marginal recomputation
    per_cand: list[list[tuple[np.ndarray, np.ndarray]]] = []
    masses = np.zeros(n, dtype=np.float64)
    for w, idx, lo in zip(weights, maps, lam_ord):
        masses += w * project_intensity(lam, idx)
        order_q = np.argsort(idx.query, kind='stable')
        qs = idx.query[order_q]
        ss = idx.start[order_q]
        ee = idx.end[order_q]
        splits = np.searchsorted(qs, np.arange(n + 1))
        per_cand.append([(ss[splits[i]:splits[i + 1]], ee[splits[i]:splits[i + 1]])
                         for i in range(n)])

    covered_max = [np.zeros(n, dtype=np.float64) for _ in maps]
    heap: list[tuple[float, int, int]] = [(-float(q[i]), i, 0) for i in range(n)]
    heapq.heapify(heap)
    selected: list[tuple[int, float]] = []

    def _marginal(cand: int) -> float:
        m = masses[cand]
        if m <= 0.0:
            return 0.0
        scale = q[cand] / m
        gain = 0.0
        for t_idx, w in enumerate(weights):
            w_scale = w * scale
            lo = lam_ord[t_idx]
            cur = covered_max[t_idx]
            starts, ends = per_cand[t_idx][cand]
            for s_pos, e_pos in zip(starts, ends):
                diff = w_scale * lo[s_pos:e_pos] - cur[s_pos:e_pos]
                gain += float(diff[diff > 0.0].sum())
        return gain

    for step in range(min(n, budget)):
        while True:
            neg_ub, cand, stamped = heapq.heappop(heap)
            if stamped == step:
                gain = -neg_ub
                break
            gain = _marginal(cand)
            if not heap or gain >= -heap[0][0] - 1e-14:
                break
            heapq.heappush(heap, (-gain, cand, step))
        selected.append((cand, float(gain)))
        m = masses[cand]
        if m > 0.0:
            scale = q[cand] / m
            for t_idx, w in enumerate(weights):
                w_scale = w * scale
                lo = lam_ord[t_idx]
                cur = covered_max[t_idx]
                starts, ends = per_cand[t_idx][cand]
                for s_pos, e_pos in zip(starts, ends):
                    np.maximum(cur[s_pos:e_pos], w_scale * lo[s_pos:e_pos], out=cur[s_pos:e_pos])
    return selected
