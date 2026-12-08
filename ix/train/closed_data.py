"""Eight-image inputs and temporally coherent train-only device-domain augmentation."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance

from ix.data.cathaction import Clip
from ix.features.budget_images import budget_images

QUESTION = '这些图像按时间排列。判断片段的匿名动作类别，编号为0至5。仅回答一个数字。'


@dataclass(frozen=True)
class InputConfig:
    pixels: int = 65536
    augmentation_probability: float = 0.5
    augmentation_size: int = 512
    seed: int = 42


def coherent_augmentation(images: list[Image.Image], generator: np.random.Generator,
                           size: int = 512) -> list[Image.Image]:
    width, height = images[0].size
    crop = bool(generator.random() < 0.5)
    side = max(1, round(min(width, height) * generator.uniform(0.9, 1))) if crop else \
        max(width, height)
    left = int(generator.integers(0, width - side + 1)) if crop else (width - side) // 2
    top = int(generator.integers(0, height - side + 1)) if crop else (height - side) // 2
    box = (left, top, left + side, top + side)
    brightness = float(generator.uniform(0.9, 1.1))
    contrast = float(generator.uniform(0.9, 1.1))
    noise = generator.normal(0, 1.5, (size, size, 1)).astype('float32')
    output = []
    for image in images:
        value = image.convert('RGB').crop(box).resize((size, size), Image.Resampling.BICUBIC)
        value = ImageEnhance.Brightness(value).enhance(brightness)
        value = ImageEnhance.Contrast(value).enhance(contrast)
        array = np.asarray(value, dtype='float32') + noise
        output.append(Image.fromarray(array.clip(0, 255).astype('uint8')))
    return output


def input_images(clip: Clip, representation: str, training: bool = False,
                  visit: int = 0, config: InputConfig = InputConfig()
                  ) -> tuple[list[Image.Image], dict[str, Any]]:
    assert representation in ('gray8', 'trgb8')
    images = budget_images(clip, representation)
    seed = int.from_bytes(hashlib.sha256(
        f'{config.seed}:{visit}:{clip.sample_id}'.encode()).digest()[:8], 'big')
    generator = np.random.default_rng(seed)
    augment = training and generator.random() < config.augmentation_probability
    if augment:
        images = coherent_augmentation(images, generator, config.augmentation_size)
    return images, {'augmented': bool(augment), 'visit': visit,
                     'geometry_shared_across_frames': True, 'noise_shared_across_frames': True}


def prepare_batch(clip: Clip, representation: str, processor: Any, training: bool = False,
                   visit: int = 0, config: InputConfig = InputConfig()) -> tuple[Any, dict]:
    images, audit = input_images(clip, representation, training, visit, config)
    content = [{'type': 'image', 'image': image} for image in images]
    content.append({'type': 'text', 'text': QUESTION})
    prompt = processor.apply_chat_template([{'role': 'user', 'content': content}],
                                           tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prompt], images=images, return_tensors='pt', padding=False,
                      size={'shortest_edge': config.pixels, 'longest_edge': config.pixels})
    assert batch['input_ids'].shape[0] == 1
    audit['visual_tokens'] = int((batch['image_grid_thw'].prod(-1) // 4).sum())
    audit['input_tokens'] = int(batch['input_ids'].shape[1])
    audit['labels_in_prompt'] = False
    return batch, audit
