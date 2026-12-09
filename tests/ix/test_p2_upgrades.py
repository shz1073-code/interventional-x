"""Pure-CPU unit tests for P2-a RL study math, P2-b boundary refiner, and P2-c HTML dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ix.obs.dashboard_export import export_dashboard, render_dashboard_html, summarize_spans
from ix.train.action_rl_study import (
    detect_reward_hacking, group_relative_advantages, inverse_frequency_weights, paired_video_delta
)
from ix.vision.boundary_refiner import (
    BoundaryRefinerConfig, decode_boundary_aware, feature_change_curve
)


def test_rl_study_advantages_weights_and_hacking_detector() -> None:
    labels = np.array([0, 1, 2, 3, 4] + [5] * 25)
    weights = inverse_frequency_weights(labels, classes=6, max_weight=4.0)
    assert weights.shape == (6,) and weights[5] < weights[0]
    assert np.isclose(weights.sum(), 6.0, atol=1e-4)
    with pytest.raises(ValueError, match='all_classes'):
        inverse_frequency_weights(np.array([0, 0, 5, 5]), classes=6)

    # Identical group rewards yield zero advantage; Dr.GRPO keeps scale without std cancellation
    rewards = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 0.0]])
    std_adv = group_relative_advantages(rewards, normalize_std=True)
    assert np.allclose(std_adv[0], 0.0)
    assert std_adv[1, 0] > 0 and std_adv[1, 1] < 0
    scaled_rewards = rewards * 3.0
    assert np.allclose(group_relative_advantages(scaled_rewards, True), std_adv, atol=1e-5)
    dr_adv = group_relative_advantages(scaled_rewards, normalize_std=False)
    assert np.allclose(dr_adv[1], [1.5, -1.5, 1.5, -1.5])

    traj = [
        {'epoch': 0, 'dev_class5_share': 0.50, 'dev_macro_f1': 0.50},
        {'epoch': 5, 'dev_class5_share': 0.62, 'dev_macro_f1': 0.42},
    ]
    audit = detect_reward_hacking(traj, 0.50, 0.50)
    assert audit['majority_collapse_observed'] is True
    assert audit['class5_share_surge_pp'] == pytest.approx(12.0)

    y = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5])
    vids = np.array(['v1'] * 6 + ['v2'] * 6)
    pred_a = np.full(12, 5)
    delta = paired_video_delta(y, pred_a, y, vids)
    assert delta['delta_f1_b_minus_a'] > 0.5 and delta['mcnemar_exact_p'] < 0.01


def test_boundary_refiner_snaps_tight_short_action_and_blocks_unobservable() -> None:
    rng = np.random.default_rng(7)
    feats = np.zeros((20, 16), dtype='float32')
    feats[:, 0] = 1.0
    feats[8:12, 0] = 0.0
    feats[8:12, 1] = 1.0
    curve = feature_change_curve(feats)
    assert curve.shape == (20,) and curve[8] > curve[3] and curve[12] > curve[15]

    centers = np.arange(20) * 8 + 32
    probs = np.zeros((20, 6), dtype='float32')
    probs[:, 5] = 0.90
    probs[8:12, 2] = 0.85
    probs[8:12, 5] = 0.05
    observable = np.ones(20, dtype=bool)
    observable[0:4] = False
    probs[1:3, 0] = 0.95  # Unobservable frozen frames must never emit proposals

    cfg = BoundaryRefinerConfig(thresholds=(0.3, 0.6), edge_scales=(0.25, 0.5))
    rows = decode_boundary_aware('vid-short', centers, probs, (0, 220), cfg,
                                 observable=observable, feature_changes=curve)
    assert rows and all(r['label'] == 2 for r in rows)
    # Tightest proposal must be narrower than P1-b's minimum 64-frame fixed window
    min_width = min(r['stop'] - r['start'] for r in rows)
    assert min_width < 64
    assert rng.random() >= 0.0


def test_dashboard_exporter_summarizes_and_escapes_xss(tmp_path: Path) -> None:
    spans = [
        {'trace_id': 'abc123456789', 'stage': 'intent', 'adapter_id': 'qwen35_4b_base',
         'duration_ms': 42.5},
        {'trace_id': 'abc123456789', 'stage': '<script>alert(1)</script>',
         'attempted_adapter_id': 'D1_v2', 'duration_ms': 185.0, 'error': 'timeout'},
    ]
    summary = summarize_spans(spans)
    assert summary['span_count'] == 2 and summary['error_count'] == 1
    assert summary['adapters'] == {'qwen35_4b_base': 1, 'D1_v2': 1}

    spans_file = tmp_path / 'spans.jsonl'
    spans_file.write_text('\n'.join(json.dumps(s) for s in spans) + '\n', encoding='utf-8')
    out_html = export_dashboard(
        tmp_path / 'report.html',
        title='Trace <Test>',
        spans_path=spans_file,
        benchmarks={'RL Study': [{'arm': 'Verifiable DPO', 'macro_f1': '44.03%'}]},
    )
    rendered = out_html.read_text(encoding='utf-8')
    assert '<script>alert(1)</script>' not in rendered
    assert '&lt;script&gt;alert(1)&lt;/script&gt;' in rendered
    assert 'Verifiable DPO' in rendered and 'qwen35_4b_base' in rendered
    assert 'No spans supplied.' in render_dashboard_html('Empty', [])
