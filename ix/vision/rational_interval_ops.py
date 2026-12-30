"""Exact rational-threshold 1D interval-range projection, 3-thresh submodular & matroid ops."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import heapq

import numpy as np


@dataclass(frozen=True)
class RationalIndex:
    size: int
    order: np.ndarray
    query: np.ndarray
    start: np.ndarray
    end: np.ndarray


def build_rational_index(
    grid: np.ndarray, queries: np.ndarray, num: int, den: int
) -> RationalIndex:
    """Exact 1D interval-range incidence for tIoU(p, h) >= num / den (0 < num < den)."""
    if num <= 0 or den <= num:
        raise ValueError('expected rational threshold in (0, 1)')
    q_arr = np.asarray(queries, dtype=np.int64)
    g_arr = np.asarray(grid, dtype=np.int64)
    if q_arr.size == 0:
        q_arr = q_arr.reshape(0, 2)
    if g_arr.size == 0:
        g_arr = g_arr.reshape(0, 2)
    if q_arr.ndim != 2 or q_arr.shape[1] != 2 or g_arr.ndim != 2 or g_arr.shape[1] != 2:
        raise ValueError('expected (N, 2) interval arrays')
    x, y = q_arr.T
    l, r = g_arr.T
    a, d = y - x, r - l
    if (a <= 0).any() or (d <= 0).any():
        raise ValueError('empty interval')
    order, rows = [], []
    offset = 0

    def add(ids: np.ndarray, first: np.ndarray, last: np.ndarray) -> None:
        nonlocal offset
        valid = np.flatnonzero(last > first)
        if len(valid):
            rows.append(np.stack([valid, first[valid] + offset, last[valid] + offset]))
        order.append(ids)
        offset += len(ids)

    if len(g_arr):
        low, high = int(l.min()), int(r.max())
        families = ((l == low, x - low), ((r == high) & (l != low), high - y))
        for mask, gap in families:
            ids = np.flatnonzero(mask)
            ids = ids[np.argsort(d[ids])]
            inside = a + np.minimum(gap, 0)
            first = np.searchsorted(den * d[ids], (den + num) * gap.clip(min=0) + num * a)
            last = np.searchsorted(num * d[ids], (den + num) * inside - num * a, side='right')
            add(ids, first, last)
        inner = (l != low) & (r != high)
        for width in np.unique(d[inner]):
            ids = np.flatnonzero(inner & (d == width))
            ids = ids[np.argsort(l[ids])]
            m = (num * (a + width) + den + num - 1) // (den + num)
            first = np.searchsorted(l[ids], x + m - width)
            last = np.searchsorted(l[ids], y - m, side='right')
            add(ids, first, np.where(m <= np.minimum(a, width), last, first))

    flat = np.concatenate(order) if order else np.empty(0, dtype=np.int32)
    parts = np.concatenate(rows, axis=1) if rows else np.empty((3, 0), dtype=np.int32)
    return RationalIndex(len(x), flat.astype(np.int32), *(p.astype(np.int32) for p in parts))


def project_intensity(lam: np.ndarray, index: RationalIndex) -> np.ndarray:
    """Exact O(|H| + R) threshold neighborhood sum via 1D prefix sums."""
    arr = np.asarray(lam, dtype=np.float64)
    if len(arr) != len(index.order):
        raise ValueError('intensity length mismatch')
    shape = (index.size, *arr.shape[1:])
    prefix = np.zeros((len(arr) + 1, *shape[1:]), dtype=np.float64)
    np.cumsum(arr[index.order], axis=0, out=prefix[1:])
    out = np.zeros(shape, dtype=np.float64)
    if len(index.query):
        np.add.at(out, index.query, prefix[index.end] - prefix[index.start])
    return out


def transpose_intensity(grad: np.ndarray, index: RationalIndex) -> np.ndarray:
    """Exact linear adjoint of project_intensity: <K lam, g> == <lam, K^T g>."""
    arr = np.asarray(grad, dtype=np.float64)
    shape = (len(index.order) + 1, *arr.shape[1:])
    delta = np.zeros(shape, dtype=np.float64)
    if len(index.query):
        np.add.at(delta, index.end, arr[index.query])
        np.add.at(delta, index.start, -arr[index.query])
    out = np.empty_like(delta[1:])
    out[index.order] = delta[:0:-1].cumsum(0)[::-1]
    return out


def multi_threshold_submodular_decode(
    grid: np.ndarray,
    quality: np.ndarray,
    budget: int,
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
    weights: tuple[float, ...] = (0.2, 0.6, 0.2),
    intensity: np.ndarray | None = None,
) -> list[tuple[int, float]]:
    """Exact CELF lazy-greedy multi-threshold Quality-Anchored Submodular Decoder."""
    g = np.asarray(grid, dtype=np.int64)
    q = np.asarray(quality, dtype=np.float64)
    if len(thresholds) != len(weights) or any(w <= 0 for w in weights):
        raise ValueError('positive matching weights required')
    if g.size == 0 or budget <= 0:
        return []
    if g.ndim != 2 or g.shape[1] != 2:
        raise ValueError('expected (N, 2) interval grid')
    n = len(g)
    if q.ndim != 1 or len(q) != n:
        raise ValueError('quality length mismatch')
    lam = np.ones(n, dtype=np.float64) if intensity is None else np.asarray(intensity, float)
    if lam.ndim != 1 or len(lam) != n:
        raise ValueError('intensity length mismatch')
    if not np.isfinite(lam).all() or (lam < 0.0).any():
        raise ValueError('intensity must be finite and non-negative')
    k_bud = min(n, budget)
    # Build exact rational indices & sparse adjacency rows per threshold
    ratios = [Fraction(t).limit_denominator(1000) for t in thresholds]
    idxs = [build_rational_index(g, g, fr.numerator, fr.denominator) for fr in ratios]

    # Precompute normalized neighborhood edges per candidate
    nbr_h: list[np.ndarray] = []
    nbr_e: list[np.ndarray] = []
    init_gains: list[float] = []
    row_ranges: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
    for t_i, idx in enumerate(idxs):
        for q_i, s, e in zip(idx.query, idx.start, idx.end):
            row_ranges[int(q_i)].append((t_i, int(s), int(e)))

    for i in range(n):
        hs, vs = [], []
        for t_i, s, e in row_ranges[i]:
            ids = idxs[t_i].order[s:e]
            hs.append(ids + t_i * n)
            vs.append(lam[ids] * weights[t_i])
        if hs:
            h_cat = np.concatenate(hs)
            v_cat = np.concatenate(vs)
            tot = float(v_cat.sum())
            if tot > 0.0:
                e_cat = (v_cat / tot) * q[i]
                init_gains.append(float(q[i]))
            else:
                e_cat = np.zeros_like(v_cat)
                init_gains.append(0.0)
        else:
            h_cat = np.empty(0, dtype=np.int64)
            e_cat = np.empty(0, dtype=np.float64)
            init_gains.append(0.0)
        nbr_h.append(h_cat)
        nbr_e.append(e_cat)

    best = np.zeros(len(thresholds) * n, dtype=np.float64)
    heap = [(-init_gains[i], i, 0) for i in range(n)]
    heapq.heapify(heap)
    selected: list[tuple[int, float]] = []
    for step in range(k_bud):
        while heap[0][2] != step:
            _, cand, _ = heapq.heappop(heap)
            h_c, e_c = nbr_h[cand], nbr_e[cand]
            gain = float(np.maximum(e_c - best[h_c], 0.0).sum()) if len(h_c) else 0.0
            heapq.heappush(heap, (-min(gain, init_gains[cand]), cand, step))
        neg, winner, _ = heapq.heappop(heap)
        selected.append((winner, float(-neg)))
        h_w, e_w = nbr_h[winner], nbr_e[winner]
        if len(h_w):
            best[h_w] = np.maximum(best[h_w], e_w)
    return selected


def max_matching_cardinality(
    preds: np.ndarray, gts: np.ndarray, tau: float = 0.5
) -> int:
    """Exact bipartite maximum-matching rank of the transversal matroid F_{tau,Y}(S)."""
    p = np.asarray(preds, dtype=np.int64)
    g = np.asarray(gts, dtype=np.int64)
    if len(p) == 0 or len(g) == 0:
        return 0
    inter = np.maximum(0, np.minimum(p[:, None, 1], g[None, :, 1]) - np.maximum(
        p[:, None, 0], g[None, :, 0]
    ))
    union = (p[:, 1] - p[:, 0])[:, None] + (g[:, 1] - g[:, 0])[None, :] - inter
    adj = [np.flatnonzero(inter[i] >= tau * union[i] - 1e-12).tolist() for i in range(len(p))]

    match_g = [-1] * len(g)

    def augment(u: int, seen: list[bool]) -> bool:
        for v in adj[u]:
            if seen[v]:
                continue
            seen[v] = True
            if match_g[v] == -1 or augment(match_g[v], seen):
                match_g[v] = u
                return True
        return False

    matched = 0
    for u in range(len(p)):
        if augment(u, [False] * len(g)):
            matched += 1
    return matched
