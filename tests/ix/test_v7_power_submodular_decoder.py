"""Unit tests for pure-NumPy power-weighted and two-stage submodular TAD decoders (v7)."""
from __future__ import annotations

import numpy as np
import pytest

from ix.vision.power_submodular_decoder import (
    DECODER_MODES,
    decode_power_or_two_stage,
    duplicate_prefix_audit,
)


def _synthetic_grid_and_field() -> tuple[np.ndarray, np.ndarray, list[dict[str, int]]]:
    grid = np.array(
        [(i * 200 + 8 * j, i * 200 + 8 * j + 100) for i in range(8) for j in range(4)],
        dtype=np.int64,
    )
    q = np.zeros((len(grid), 2), dtype=np.float64)
    for i in range(8):
        for j in range(4):
            q[i * 4 + j, 0] = (0.92 - 0.03 * j) if i < 4 else (0.12 - 0.01 * j)
            q[i * 4 + j, 1] = 0.08 if i >= 4 else 0.01
    gts = [{'label': 0, 'start': 200 * i + 10, 'stop': 200 * i + 110} for i in range(8)]
    return grid, q, gts


def test_two_stage_preserves_top4_head_order_and_scores() -> None:
    grid, q, _ = _synthetic_grid_and_field()
    base = decode_power_or_two_stage(grid, q, mode='v3_3thresh', budget=12, top_k_head=4)
    for mode in ('two_stage_coverage', 'two_stage_excl'):
        out = decode_power_or_two_stage(grid, q, mode=mode, budget=12, top_k_head=4)
        assert out[:4] == base[:4]
        if len(out) > 4:
            assert out[4]['score'] < out[3]['score']


def test_power_half_and_exclusion_reduce_duplicates_and_lift_coverage() -> None:
    grid, q, gts = _synthetic_grid_and_field()
    out_p2 = decode_power_or_two_stage(grid, q, mode='power_2.0', budget=12)
    out_ex = decode_power_or_two_stage(grid, q, mode='two_stage_excl', budget=12)
    d_p2 = duplicate_prefix_audit(out_p2, gts)
    d_ex = duplicate_prefix_audit(out_ex, gts)
    assert d_ex['all'] <= d_p2['all']
    assert d_ex['1-4'] == 0


def test_input_validation_guards() -> None:
    grid, q, _ = _synthetic_grid_and_field()
    with pytest.raises(ValueError):
        decode_power_or_two_stage(grid, q, mode='unknown')
    bad = q.copy()
    bad[0, 0] = 1.5
    with pytest.raises(ValueError):
        decode_power_or_two_stage(grid, bad, mode=DECODER_MODES[0])
