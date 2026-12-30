"""Power-weighted and two-stage coverage/exclusion submodular TAD decoders (pure NumPy)."""
from __future__ import annotations

from typing import Any

import numpy as np

from ix.vision.rational_interval_ops import multi_threshold_submodular_decode

TAUS = (0.3, 0.5, 0.7)
WEIGHTS = (0.2, 0.6, 0.2)
DECODER_MODES = (
    'v3_3thresh',
    'power_0.5',
    'power_2.0',
    'two_stage_coverage',
    'two_stage_excl',
)


def _tiou_vec(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    inter = np.maximum(0, np.minimum(box[1], others[:, 1]) - np.maximum(box[0], others[:, 0]))
    union = (box[1] - box[0]) + (others[:, 1] - others[:, 0]) - inter
    return inter / np.maximum(union, 1)


def decode_power_or_two_stage(
    grid: np.ndarray,
    quality: np.ndarray,
    mode: str = 'power_0.5',
    budget: int = 60,
    top_k_head: int = 4,
    excl_tau: float = 0.5,
) -> list[dict[str, Any]]:
    """Decode multi-class [N, C] probability field with power scaling or two-stage tail control.

    For `two_stage_*` modes, the top `top_k_head` global video detections from the precision
    `v3_3thresh` decoder retain their exact order and scores, while remaining budget slots are
    filled with `q ** 0.5` submodular coverage (optionally excluding `tIoU >= excl_tau` around
    already picked intervals) and strictly rescaled below `min(head_scores)` so Top-K ranking is
    guaranteed invariant.
    """
    g = np.asarray(grid, dtype=np.int64)
    q = np.asarray(quality, dtype=np.float64)
    if mode not in DECODER_MODES:
        raise ValueError(f'unsupported mode: {mode}')
    if (q.ndim != 2 or g.ndim != 2 or g.shape[1] != 2
            or len(q) != len(g) or len(g) == 0 or budget < 1):
        raise ValueError('invalid grid, quality field, or budget')
    if (g[:, 1] <= g[:, 0]).any():
        raise ValueError('empty interval')
    if not np.isfinite(q).all() or (q < 0.0).any() or (q > 1.0).any():
        raise ValueError('quality field must lie in [0, 1]')

    n_cls = q.shape[1]
    if mode in ('v3_3thresh', 'power_0.5', 'power_2.0'):
        gamma = 1.0 if mode == 'v3_3thresh' else float(mode.split('_')[1])
        rows: list[dict[str, Any]] = []
        for c in range(n_cls):
            picks = multi_threshold_submodular_decode(
                g, np.power(q[:, c], gamma), budget, TAUS, WEIGHTS
            )
            for idx, score in picks:
                rows.append({
                    'label': c,
                    'start': int(g[idx, 0]),
                    'stop': int(g[idx, 1]),
                    'score': float(score),
                })
        rows.sort(key=lambda r: (-r['score'], r['label'], r['start'], r['stop']))
        return rows

    if top_k_head < 0:
        raise ValueError(f'top_k_head must be >= 0, got {top_k_head}')
    if not (0.0 < excl_tau <= 1.0):
        raise ValueError(f'excl_tau must lie in (0, 1], got {excl_tau}')

    # Stage 1: precision head from v3_3thresh (positive marginal gain only)
    head_pool: list[tuple[float, int, int]] = []
    if top_k_head > 0:
        for c in range(n_cls):
            for idx, score in multi_threshold_submodular_decode(
                g, q[:, c], top_k_head, TAUS, WEIGHTS,
            ):
                if float(score) > 0.0:
                    head_pool.append((float(score), c, int(idx)))
    head_pool.sort(key=lambda t: (-t[0], t[1], int(g[t[2], 0]), int(g[t[2], 1])))
    head = head_pool[:top_k_head]
    floor = min((h[0] for h in head if h[0] > 0.0), default=1.0)
    picked_by_cls: dict[int, set[int]] = {c: set() for c in range(n_cls)}
    for _, c, idx in head:
        picked_by_cls[c].add(idx)

    # Stage 2: coverage tail with q ** 0.5 (+ optional binary exclusion)
    excl = mode == 'two_stage_excl'
    tail_raw: list[tuple[float, int, int]] = []
    for c in range(n_cls):
        rem = budget - len(picked_by_cls[c])
        if rem <= 0:
            continue
        field = np.power(q[:, c], 0.5).copy()
        for idx in picked_by_cls[c]:
            field[idx] = 0.0
            if excl:
                field[_tiou_vec(g[idx], g) >= excl_tau] = 0.0
        if not excl:
            picks = multi_threshold_submodular_decode(g, field, rem, TAUS, WEIGHTS)
            for idx, score in picks:
                if idx not in picked_by_cls[c] and score > 0.0:
                    tail_raw.append((float(score), c, int(idx)))
        else:
            chosen = set(picked_by_cls[c])
            for _ in range(rem):
                idx = int(np.argmax(field))
                score = float(field[idx])
                if score <= 0.0 or idx in chosen:
                    break
                chosen.add(idx)
                tail_raw.append((score, c, idx))
                field[_tiou_vec(g[idx], g) >= excl_tau] = 0.0

    # Strictly monotone tail rescaling < floor so Top-K head order never changes
    max_tail = max((t[0] for t in tail_raw), default=1.0)
    scale = (0.5 * floor / max_tail) if max_tail > 0.0 else 0.0
    out = [
        {'label': c, 'start': int(g[idx, 0]), 'stop': int(g[idx, 1]), 'score': s}
        for s, c, idx in head
    ]
    tail_raw.sort(key=lambda t: (-t[0], t[1], int(g[t[2], 0]), int(g[t[2], 1])))
    for s, c, idx in tail_raw:
        out.append({
            'label': c, 'start': int(g[idx, 0]), 'stop': int(g[idx, 1]), 'score': float(s * scale)
        })
    return out


def duplicate_prefix_audit(
    preds: list[dict[str, Any]],
    gts: list[dict[str, Any]],
    tau: float = 0.5,
) -> dict[str, int]:
    """Count duplicate same-class detections hitting already-matched GT by rank prefix."""
    ordered = sorted(preds, key=lambda r: (-float(r['score']), int(r['label']), int(r['start'])))
    matched: set[int] = set()
    counts = {'1-4': 0, '5-20': 0, '21-60': 0, '61+': 0, 'all': 0}
    for rank, pred in enumerate(ordered, 1):
        best_j = -1
        best_iou = 0.0
        for j, gt in enumerate(gts):
            if int(gt['label']) != int(pred['label']):
                continue
            inter = max(0, min(int(pred['stop']), int(gt['stop']))
                        - max(int(pred['start']), int(gt['start'])))
            union = ((int(pred['stop']) - int(pred['start']))
                     + (int(gt['stop']) - int(gt['start'])) - inter)
            iou = inter / max(union, 1)
            if iou >= tau and iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0:
            if best_j in matched:
                bucket = ('1-4' if rank <= 4 else '5-20' if rank <= 20
                          else '21-60' if rank <= 60 else '61+')
                counts[bucket] += 1
                counts['all'] += 1
            else:
                matched.add(best_j)
    return counts
