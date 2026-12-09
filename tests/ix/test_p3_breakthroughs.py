"""Pure-CPU unit tests for P3-a rig-invariant fusion and P3-b ActionFormer-lite detector."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ix.train.rig_invariant_fusion import compute_video_means, pool_sequence_rich
from ix.train.temporal_detector import (
    LEVEL_STRIDES, build_video_sequence, decode_pyramid_proposals, encode_pyramid_targets
)


def _dummy_clip(vid: str) -> SimpleNamespace:
    return SimpleNamespace(video_id=vid)


def test_p3a_video_centering_removes_static_rig_bias() -> None:
    rng = np.random.default_rng(123)
    rig_bias = np.zeros(16, dtype='float32')
    rig_bias[0] = 50.0  # Strong static rig fingerprint along dim 0
    dyn = rng.normal(0.0, 1.0, size=(8, 16)).astype('float32')
    seq_a = dyn + rig_bias[None, :]
    seq_b = dyn + (rig_bias * 2.0)[None, :]
    clips = [_dummy_clip('v1'), _dummy_clip('v2')]
    means = compute_video_means(clips, [seq_a, seq_b])
    pooled_a = pool_sequence_rich(seq_a, means['v1'])
    pooled_b = pool_sequence_rich(seq_b, means['v2'])
    assert pooled_a.shape == (16 * 6,)
    # After unsupervised per-video centering, two different static rig offsets converge closely
    cos = float(np.dot(pooled_a, pooled_b) / (
        np.linalg.norm(pooled_a) * np.linalg.norm(pooled_b) + 1e-12
    ))
    assert cos > 0.90


def test_p3b_pyramid_targets_and_decode_respect_observability() -> None:
    feats = np.random.default_rng(7).normal(size=(40, 32)).astype('float32')
    seq = build_video_sequence(feats)
    assert seq.shape == (40, 64) and np.isfinite(seq).all()

    starts = np.arange(40, dtype='int64') * 8
    intervals = [{'video_id': 'v1', 'label': 2, 'start': 80, 'stop': 152}]
    targets = encode_pyramid_targets(starts, intervals, num_classes=5)
    assert len(targets) == len(LEVEL_STRIDES)
    assert any(t['pos_mask'].any() for t in targets)

    # Round-trip decode ground-truth targets should recover high-IoU label-2 proposal
    level_outs = [
        (t['cls'], t['reg'], t['centerness']) for t in targets
    ]
    obs = np.ones(40, dtype=bool)
    rows = decode_pyramid_proposals('v1', (0, 320), starts, level_outs,
                                    score_threshold=0.5, centerness_power=0.5,
                                    nms_sigma=0.5, observable_cells=obs)
    assert rows and rows[0]['label'] == 2
    assert abs(rows[0]['start'] - 80) <= 16 and abs(rows[0]['stop'] - 152) <= 16

    # Fully frozen unobservable video must yield zero proposals
    frozen_rows = decode_pyramid_proposals('v1', (0, 320), starts, level_outs,
                                           score_threshold=0.5, centerness_power=0.5,
                                           nms_sigma=0.5, observable_cells=np.zeros(40, dtype=bool))
    assert frozen_rows == []
