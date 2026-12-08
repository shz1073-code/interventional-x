"""Synthetic overlap, bootstrap and injected temporal-tool contracts."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from ix.eval.temporal_metrics import average_precision, with_bootstrap
from ix.vision.temporal_localization import (
    LocalizationConfig, TemporalLocator, proposals, temporal_iou, window_features
)


def row(start: int = 1, stop: int = 10, score: float = 1) -> dict[str, Any]:
    return dict(video_id='synthetic', start=start, stop=stop, score=score, label=0)


def test_inclusive_ap_duplicate_and_empty() -> None:
    assert temporal_iou(row(), row(10, 20)) == pytest.approx(1 / 20)
    assert average_precision([row()], [row(), row()], 0.5) == (1, 1)
    assert average_precision([row()], [], 0.5) == (0, 0)
    value = with_bootstrap([row()], [row()], ['synthetic'], repeats=10)
    assert value['0.5']['mAP'] == 0.2
    assert value['0.5']['ci95'] == [0.2, 0.2]
    assert value['proposal_class_agnostic']['0.5']['mAP'] == 1


def test_head_feature_parity_and_frozen_gate() -> None:
    from ix.train.action_probe import aggregate

    rng = np.random.default_rng(42)
    features = rng.normal(size=(8, 2560)).astype('float32')
    normalized = features / np.linalg.norm(features, axis=1, keepdims=True)
    np.testing.assert_allclose(window_features(features),
                               aggregate(normalized, 'TemporalDiffPool', 'raw'), atol=1e-7)
    probabilities = np.zeros((3, 6))
    probabilities[:, 0] = 1
    config = LocalizationConfig(smoothing=1)
    assert proposals('synthetic', np.array([8, 16, 24]), probabilities, (0, 32), config)
    assert not proposals('synthetic', np.array([8, 16, 24]), probabilities, (0, 32),
                         config, np.zeros(3, dtype=bool), smooth=True)


def test_injected_capability_contract(tmp_path: Path) -> None:
    from ix.agent.observability_gate import ObservabilityGate
    from ix.registry.case_registry import CaseRegistry
    from ix.tools.adapters import CapabilityAdapters
    from ix.tools.base import ToolContext
    import threading

    image = tmp_path / 'frame.png'
    Image.new('L', (32, 32)).save(image)
    cases = CaseRegistry([tmp_path])
    cases.register({'case_id': 'synthetic', 'frame_root': str(tmp_path),
                    'frames': ['frame.png'], 'fov_xyxy': [0, 0, 32, 32],
                    'metadata': {'video_id': 'synthetic'}})
    probability = np.zeros((2, 6))
    probability[:, 1] = 1
    cached = dict(video_id='synthetic', centers=[4, 12], probabilities=probability,
                  bounds=(0, 20), observable=[True, True])
    locator = TemporalLocator(lambda record: cached, LocalizationConfig(smoothing=1))
    adapters = CapabilityAdapters(cases, ObservabilityGate(), lambda case, window: {},
                                  lambda query, original: {}, locator=locator)
    context = ToolContext('synthetic', 'query', threading.Event())
    value = adapters.locate({}, context)
    assert value['status'] == 'completed'
    assert value['coordinate_system'] == 'absolute_source_frame_inclusive'
    assert value['candidates'][0]['label'] == 1
    with pytest.raises(ValueError, match='identity'):
        locator({'case_id': 'synthetic', 'video_id': 'different'})


def test_soft_nms_is_classwise_and_does_not_mutate() -> None:
    from ix.vision.temporal_localization import soft_nms

    original = [row(), row(2, 11, 0.9), {**row(2, 11, 0.8), 'label': 1}]
    selected = soft_nms(original, 0.5)
    assert original[1]['score'] == 0.9
    assert selected[0]['score'] == 1
    assert next(item['score'] for item in selected if item['label'] == 1) == 0.8
    assert next(item['score'] for item in selected if item['start'] == 2 and
                item['label'] == 0) < 0.9


def test_shared_decode_is_pixel_identical(tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    from ix.data.cathaction import Clip
    from ix.features.vlm_vision import compensated_rgb

    def frame_path(self: Clip, index: int) -> Path:
        return tmp_path / f'parity{index}.png'

    monkeypatch.setattr(Clip, 'frame_path', frame_path)
    rng = np.random.default_rng(123)
    for index in range(1, 18):
        Image.fromarray(rng.integers(0, 256, (40, 48), dtype='uint8')).save(
            tmp_path / f'parity{index}.png')
    clip = Clip('synthetic', 'synthetic', 1, 17, 0, 'train', 'synthetic', 1)
    box = [2, 3, 44, 37]

    def cropped(index: int) -> Image.Image:
        with Image.open(frame_path(clip, index)) as image:
            return image.convert('L').crop(box)

    original, evidence = compensated_rgb(clip, box, 8)
    reused, reused_evidence = compensated_rgb(clip, box, 8, cropped_loader=cropped)
    assert evidence == reused_evidence
    for left, right in zip(original, reused):
        np.testing.assert_array_equal(left, right)
