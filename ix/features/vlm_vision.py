"""Audited independent-image vision features, using the accepted inner FOV."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from ix.data.cathaction import Clip, sample_indices
from ix.data.cpu_protocol import cpu_clips
from ix.features.images import clip_images, open_gray
from ix.features.motion import clip_key
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256

OUTPUT = ROOT / 'outputs/v4_p01b'
KINDS = ('gray16_per_frame', 'trgb8_per_frame')


@dataclass(frozen=True)
class VisionConfig:
    representation: str = 'gray16_per_frame'
    pixels: int = 65536
    batch_images: int = 8
    workers: int = 4
    gray_frames: int = 16
    temporal_rgb_frames: int = 8
    max_shard_clips: int = 1000
    version: str = 'inner5_independent_images_compensated_trgb_v1'


def feature_paths(clip: Clip, kind: str) -> tuple[Path, Path]:
    assert kind in KINDS
    folder = OUTPUT / 'features' / kind / clip.video_id
    return folder / f'{clip_key(clip)}.npy', folder / f'{clip_key(clip)}.json'


def load_feature(clip: Clip, kind: str) -> np.ndarray:
    path, sidecar = feature_paths(clip, kind)
    record = read_json(sidecar)
    assert record['sample_id'] == clip.sample_id
    assert record['sha256'] == sha256(path)
    protocol = OUTPUT / f'{kind}.protocol.json'
    if protocol.exists():
        assert record['protocol_sha256'] == sha256(protocol)
    value = np.load(path, allow_pickle=False)
    expected = 16 if kind == KINDS[0] else 8
    assert value.shape == (expected, 2560) and value.dtype == np.float16
    assert np.isfinite(value).all()
    return value


def valid_cache(clip: Clip, kind: str, protocol_sha: str) -> bool:
    path, sidecar = feature_paths(clip, kind)
    if not path.exists() or not sidecar.exists():
        return False
    try:
        record = read_json(sidecar)
        if record['protocol_sha256'] != protocol_sha:
            return False
        load_feature(clip, kind)
        return True
    except (AssertionError, OSError, ValueError, KeyError):
        return False


def save_feature(clip: Clip, kind: str, value: np.ndarray, metadata: dict[str, Any]) -> None:
    path, sidecar = feature_paths(clip, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.npy.tmp')
    with temporary.open('wb') as stream:
        np.save(stream, value.astype('float16'), allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    atomic_json(sidecar, {'sample_id': clip.sample_id, 'shape': list(value.shape),
                         'dtype': 'float16', 'sha256': sha256(path), **metadata})


def compensated_rgb(clip: Clip, box: list[int], count: int = 8,
                    cropped_loader: Callable[[int], Image.Image] | None = None
                    ) -> tuple[list[Image.Image], list[dict[str, Any]]]:
    """Match enterprise_multimodal: bounded R=start/G=middle/B=end and safe alignment."""
    bounds = np.linspace(0, clip.length - 1, count + 1).round().astype(int)
    cache = {}
    images = []
    evidence = []
    for first, last in zip(bounds[:-1], bounds[1:]):
        indices = [clip.start + int(first), clip.start + int((first + last) // 2),
                   clip.start + int(last)]
        arrays = []
        for index in indices:
            if index not in cache:
                image = (cropped_loader(index) if cropped_loader else
                         open_gray(clip, index).crop(box))
                image.thumbnail((512, 512))
                cache[index] = np.asarray(image, dtype='float32')
            arrays.append(cache[index])
        anchor = arrays[0]
        aligned = [anchor]
        shifts = []
        for current in arrays[1:]:
            height, width = anchor.shape
            (dx, dy), response = cv2.phaseCorrelate(anchor.copy(), current.copy())
            safe = (np.isfinite([dx, dy, response]).all() and response >= 0.15 and
                    max(abs(dx), abs(dy)) <= min(height, width) * 0.03)
            shifted = current
            if safe:
                shifted = cv2.warpAffine(current, np.float32([[1, 0, -dx], [0, 1, -dy]]),
                                         (width, height), borderMode=cv2.BORDER_REFLECT)
            shifted = np.clip(shifted + np.median(anchor) - np.median(shifted), 0, 255)
            aligned.append(shifted)
            shifts.append({'xy': [float(dx), float(dy)] if np.isfinite([dx, dy]).all()
                           else None, 'applied': bool(safe),
                           'response': float(response) if np.isfinite(response) else None})
        images.append(Image.fromarray(np.stack(aligned, -1).clip(0, 255).astype('uint8')))
        evidence.append({'frame_indices': indices, 'shifts': shifts})
    return images, evidence


def prepare(clip: Clip, processor: Any, box: list[int], config: VisionConfig
            ) -> tuple[Any, list[int], dict[str, Any]]:
    alignment = []
    if config.representation == KINDS[0]:
        images = [image.convert('RGB') for image in clip_images(clip, config.gray_frames, box)]
    else:
        images, alignment = compensated_rgb(clip, box, config.temporal_rgb_frames)
    unique = []
    indices = []
    lookup = {}
    for image in images:
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        if digest not in lookup:
            lookup[digest] = len(unique)
            unique.append(image)
        indices.append(lookup[digest])
    batch = processor(images=unique,
                      size={'shortest_edge': config.pixels, 'longest_edge': config.pixels},
                      return_tensors='pt')
    assert batch['image_grid_thw'][:, 0].eq(1).all()
    return batch, indices, {'effective_box_xyxy': box, 'temporal_rgb_alignment': alignment,
                            'gray_frame_indices': sample_indices(clip.start, clip.stop, 16)}


def encode(model: Any, batch: Any, config: VisionConfig) -> tuple[np.ndarray, float]:
    import torch

    values = []
    grids = batch['image_grid_thw']
    offsets = [0] + grids.prod(-1).cumsum(0).tolist()
    torch.cuda.synchronize()
    started = time.monotonic()
    for start in range(0, len(grids), config.batch_images):
        end = min(start + config.batch_images, len(grids))
        grid = grids[start:end].to('cuda')
        pixels = batch['pixel_values'][offsets[start]:offsets[end]].to('cuda', torch.bfloat16)
        with torch.inference_mode():
            tokens = model(pixels, grid_thw=grid).pooler_output
        counts = (grid.prod(-1) // model.config.spatial_merge_size**2).tolist()
        values.extend(part.float().mean(0).cpu().numpy()
                      for part in torch.split(tokens, counts))
    torch.cuda.synchronize()
    return np.stack(values).astype('float16'), time.monotonic() - started


def encoder_audit(model: Any, processor: Any, clip: Clip, box: list[int], hashes: dict,
                  config: VisionConfig) -> dict[str, Any]:
    import torch
    from transformers import AutoVideoProcessor

    images = [image.convert('RGB') for image in clip_images(clip, 16, box)]
    batch = processor(images=images,
                      size={'shortest_edge': config.pixels, 'longest_edge': config.pixels},
                      return_tensors='pt')
    pooled, _ = encode(model, batch, config)
    video_processor = AutoVideoProcessor.from_pretrained(
        ROOT / 'data/models/Qwen3.5-4B', local_files_only=True
    )
    video = np.stack([np.asarray(image) for image in images])
    native = video_processor(videos=[video], do_sample_frames=False,
                             size={'shortest_edge': config.pixels,
                                   'longest_edge': config.pixels}, return_tensors='pt')
    grid = native['video_grid_thw'].to('cuda')
    with torch.inference_mode():
        tokens = model(native['pixel_values_videos'].to('cuda', torch.bfloat16),
                       grid_thw=grid).pooler_output
    result = {
        'vision_class': type(model).__name__, 'vision_config': model.config.to_dict(),
        'temporal_patch_size': model.config.temporal_patch_size,
        'spatial_merge_size': model.config.spatial_merge_size,
        'D': model.config.out_hidden_size, 'vision_parameters': sum(p.numel()
                                                                  for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'merger_class': type(model.merger).__name__, 'merger_repr': repr(model.merger),
        'loaded_modules': 'vision tower and merger only, no language decoder',
        'dtype': str(next(model.parameters()).dtype), 'weight_shard_sha256': hashes,
        'image_smoke': {'sample_id': clip.sample_id, 'grid_thw': batch['image_grid_thw'].tolist(),
                        'pooled_shape': list(pooled.shape)},
        'native_video_smoke': {'input_frames': 16, 'grid_thw': grid.cpu().tolist(),
                               'actual_temporal_dimension': int(grid[0, 0]),
                               'merged_token_shape': list(tokens.shape),
                               'full_corpus_native_video_extraction': False},
        'temporal_interpolation_used': False,
        'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated()
    }
    assert result['trainable_parameters'] == 0 and pooled.shape == (16, result['D'])
    atomic_json(OUTPUT / 'vision_encoder_audit.json', result)
    return result


def extract(config: VisionConfig = VisionConfig()) -> None:
    import torch
    from ix.features.qwen import load_vision

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model, processor, hashes = load_vision()
    clips = sorted(cpu_clips(), key=lambda clip: (clip.video_id, clip.start, clip.sample_id))
    fovs = read_json(ROOT / 'outputs/v4_p01a/video_fovs.json')
    protocol = {'config': asdict(config), 'weight_shard_sha256': hashes,
                'split_sha256': sha256(ROOT / 'outputs/v4_p01a/cathaction_p01a_split.json'),
                'effective_fov_sha256': sha256(ROOT / 'outputs/v4_p01a/video_fovs.json'),
                'interface': 'independent images, each grid t=1, no temporal interpolation',
                'merger_dimension': model.config.out_hidden_size,
                'temporal_rgb': 'enterprise_multimodal bounds and compensation, '
                                'pixel-parity tested'}
    path = OUTPUT / f'{config.representation}.protocol.json'
    if path.exists():
        assert read_json(path) == protocol
    else:
        atomic_json(path, protocol)
    protocol_sha = sha256(path)
    if not (OUTPUT / 'vision_encoder_audit.json').exists():
        encoder_audit(model, processor, clips[0], fovs[clips[0].video_id], hashes, config)
    assert config.representation in KINDS
    pending = [clip for clip in clips
               if not valid_cache(clip, config.representation, protocol_sha)]
    shard = pending[:config.max_shard_clips]
    already = len(clips) - len(pending)
    measured_gpu_seconds = 0.0
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(max_workers=config.workers) as executor:
        iterator = iter(shard)
        futures = deque()
        for _ in range(min(config.workers, len(shard))):
            clip = next(iterator)
            futures.append((clip, executor.submit(prepare, clip, processor,
                                                  fovs[clip.video_id], config)))
        for_number = 0
        while futures:
            clip, future = futures.popleft()
            batch, indices, metadata = future.result()
            following = next(iterator, None)
            if following:
                futures.append((following, executor.submit(prepare, following, processor,
                                                            fovs[following.video_id], config)))
            encoded, gpu_seconds = encode(model, batch, config)
            measured_gpu_seconds += gpu_seconds
            value = encoded[indices]
            assert value.shape == (16 if config.representation == KINDS[0] else 8, 2560)
            save_feature(clip, config.representation, value,
                         {'protocol_sha256': protocol_sha, **metadata})
            for_number += 1
            if for_number % 25 == 0 or for_number == len(shard):
                elapsed = time.monotonic() - started
                atomic_json(OUTPUT / 'vision_progress.json', {
                    'completed_total': already + for_number, 'total': len(clips),
                    'representation': config.representation,
                    'clips_this_shard': for_number, 'elapsed_seconds': elapsed,
                    'clips_per_second': for_number / elapsed,
                    'estimated_remaining_seconds': (len(pending) - for_number) *
                                                   elapsed / for_number,
                    'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
                    'updated_unix': time.time()
                })
                print(f'vision {already + for_number}/{len(clips)} elapsed={elapsed:.1f}',
                      flush=True)
    elapsed = time.monotonic() - started
    atomic_json(OUTPUT / 'vision_shards' / config.representation / f'{already:05d}.json', {
        'completed_before': already, 'extracted': len(shard), 'elapsed_seconds': elapsed,
        'clips_per_second': len(shard) / max(elapsed, 1e-6),
        'gpu_forward_seconds': measured_gpu_seconds,
        'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved(),
        'complete': already + len(shard) == len(clips), 'protocol_sha256': protocol_sha,
        'representation': config.representation,
        'timing_scope': 'independent representation pass, includes decode/prepare/load/checks'
    })
    del model
    torch.cuda.empty_cache()


if __name__ == '__main__':
    import sys

    extract(VisionConfig(representation=sys.argv[1] if len(sys.argv) > 1 else KINDS[0]))
