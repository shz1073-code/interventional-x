"""Decode only the exact source images needed by a frozen-feature input budget."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
from PIL import Image

from ix.data.cathaction import Clip, sample_indices
from ix.features.images import open_gray
from ix.features.vlm_vision import compensated_rgb
from ix.obs.runtime import ROOT, read_json
from ix.train.temporal_heads import BUDGETS, budget_indices


@lru_cache(maxsize=1)
def effective_boxes() -> dict[str, list[int]]:
    return read_json(ROOT / 'outputs/v4_p01a/video_fovs.json')


def budget_images(clip: Clip, budget: str) -> list[Image.Image]:
    box = effective_boxes()[clip.video_id]
    kind, count = BUDGETS[budget]
    if kind.startswith('gray'):
        source = sample_indices(clip.start, clip.stop, 16)
        indices = [source[index] for index in budget_indices(16, count)]
        cache = {}
        for index in indices:
            if index not in cache:
                cache[index] = open_gray(clip, index).crop(box).convert('RGB')
        return [cache[index].copy() for index in indices]
    if count == 8:
        return compensated_rgb(clip, box, 8)[0]
    bounds = np.linspace(0, clip.length - 1, 9).round().astype(int)
    result = []
    for index in budget_indices(8, count):
        subclip = replace(clip, start=clip.start + int(bounds[index]),
                          stop=clip.start + int(bounds[index + 1]))
        result.extend(compensated_rgb(subclip, box, 1)[0])
    return result
