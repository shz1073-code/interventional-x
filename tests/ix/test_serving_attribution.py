"""Pure-CPU verification of 2x2 serving drift attribution math."""
from __future__ import annotations

import pytest

from ix.eval.serving_attribution import compare_load, orthogonal_effects


def _row(request_id: str, repeat: int, text: str, structured: dict[str, object],
         adapter: str = 'D1_v2') -> dict[str, object]:
    return {'request_id': request_id, 'repeat': repeat, 'text': text,
            'structured': structured, 'adapter_id': adapter}


def test_compare_load_and_orthogonal_effects() -> None:
    ref = {'rows': [
        _row('v0', 0, '{"a":1}', {'catheter': {'motion': 'stationary'},
                                  'guidewire': {'motion': 'advance'}}),
        _row('t0', 0, '{"s":"ok"}', {'summary': 'ok'}, adapter='qwen35_4b_base'),
    ]}
    drifted = {'rows': [
        _row('v0', 0, '{"a":2}', {'catheter': {'motion': 'stationary'},
                                  'guidewire': {'motion': 'stationary'}}),
        _row('t0', 0, '{"s":"ok"}', {'summary': 'ok'}, adapter='qwen35_4b_base'),
    ]}
    metrics = compare_load(ref, drifted)
    assert metrics['exact_text'] == pytest.approx(0.5)
    assert metrics['motion_match'] == pytest.approx(0.5)
    effects = orthogonal_effects(1.0, 0.75, 0.25, 0.375)
    assert effects['capacity_alone_drift_pp'] == pytest.approx(25.0)
    assert effects['prefix_alone_drift_pp'] == pytest.approx(75.0)
    assert effects['interaction_drift_pp'] == pytest.approx(-37.5)
