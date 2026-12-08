"""Shared fixed-coordinate FOV, hashes and temporal color representation."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from ix.data.cathaction import Clip, sample_indices


def open_gray(clip: Clip, index: int) -> Image.Image:
    with Image.open(clip.frame_path(index)) as image:
        image.load()
        return image.convert('L')


def fixed_fov(clip: Clip) -> dict[str, Any]:
    images = [np.asarray(open_gray(clip, idx), dtype=np.uint8)
              for idx in sample_indices(clip.start, clip.stop, 4)]
    height, width = images[0].shape
    mask = np.mean(np.stack(images, axis=0), axis=0) > 12.0
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        box = [0, 0, width, height]
    else:
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    return {'box_xyxy': box, 'original_wh': [width, height]}


def clip_images(clip: Clip, count: int, box: list[int]) -> list[Image.Image]:
    cache = {}
    images = []
    for index in sample_indices(clip.start, clip.stop, count):
        if index not in cache:
            cache[index] = open_gray(clip, index).crop(box)
        images.append(cache[index].copy())
    return images


def temporal_rgb(clip: Clip, box: list[int], count: int = 8) -> list[Image.Image]:
    """R=previous, G=center, B=next, one fixed box and identical scale throughout."""
    radius = max(1, round((clip.stop - clip.start) / 16))
    cache = {}
    output = []
    for center in sample_indices(clip.start, clip.stop, count):
        channels = []
        for index in (max(clip.start, center - radius), center, min(clip.stop, center + radius)):
            if index not in cache:
                cache[index] = open_gray(clip, index).crop(box)
            channels.append(cache[index])
        output.append(Image.merge('RGB', tuple(channels)))
    return output


def perceptual_hash(image: Image.Image) -> tuple[int, int]:
    import cv2

    small = np.asarray(image.resize((32, 32)), dtype=np.float32)
    dct = cv2.dct(small)[:8, :8].flatten()
    phash = dct > np.median(dct[1:])
    dhash_image = np.asarray(image.resize((9, 8)))
    dhash = dhash_image[:, 1:] > dhash_image[:, :-1]
    return (int.from_bytes(np.packbits(phash).tobytes(), 'big'),
            int.from_bytes(np.packbits(dhash).tobytes(), 'big'))
