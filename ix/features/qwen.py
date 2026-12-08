"""Frozen Qwen vision-only embeddings, without loading the language decoder."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import time
from typing import Any
from PIL import Image

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoImageProcessor, Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from ix.data.cathaction import Clip, frozen_clips
from ix.features.images import clip_images, temporal_rgb
from ix.features.motion import cache_valid, paths, save_array
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256


@dataclass(frozen=True)
class VisionConfig:
    pixels: int = 65536
    batch_images: int = 8
    version: str = 'qwen35_frozen_merger_spatial_mean_v2_exact_pixel_reuse'
    dtype: str = 'bfloat16'
    gray_frames: int = 16
    temporal_rgb_frames: int = 8


def load_vision() -> tuple[Qwen3_5VisionModel, Any, dict[str, str]]:
    folder = ROOT / 'data/models/Qwen3.5-4B'
    config = Qwen3_5VisionConfig(**read_json(folder / 'config.json')['vision_config'])
    config._attn_implementation = 'sdpa'
    model = Qwen3_5VisionModel(config)
    mapping = read_json(folder / 'model.safetensors.index.json')['weight_map']
    prefix = 'model.visual.'
    selected = {name: filename for name, filename in mapping.items() if name.startswith(prefix)}
    state = {}
    hashes = {}
    for filename in sorted(set(selected.values())):
        hashes[filename] = sha256(folder / filename)
        expected = {row['filename']: row['sha256']
                    for row in read_json(folder / 'download_record.json')['files']}
        assert hashes[filename] == expected[filename], 'Base weight checksum differs'
        with safe_open(folder / filename, framework='pt', device='cpu') as tensors:
            for name in selected:
                if selected[name] == filename:
                    state[name.removeprefix(prefix)] = tensors.get_tensor(name)
    model.load_state_dict(state, strict=True)
    model = model.to(device='cuda', dtype=torch.bfloat16).eval()
    model.requires_grad_(False)
    processor = AutoImageProcessor.from_pretrained(folder, local_files_only=True)
    return model, processor, hashes


def prepare(clip: Clip, processor: Any, config: VisionConfig) -> tuple[dict, dict, list[int]]:
    record = read_json(paths(clip, 'motion')[1])
    box = record['fov']['box_xyxy']
    images = [image.convert('RGB') for image in clip_images(clip, 16, box)]
    images += temporal_rgb(clip, box)
    unique = []
    indices = []
    lookup = {}
    for image in images:
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digest not in lookup:
            lookup[digest] = len(unique)
            unique.append(image)
        indices.append(lookup[digest])
    batch = processor(images=unique,
                      size={'shortest_edge': config.pixels, 'longest_edge': config.pixels},
                      return_tensors='pt')
    return record, batch, indices


def encode(model: Qwen3_5VisionModel, batch: dict, config: VisionConfig) -> np.ndarray:
    output = []
    grids = batch['image_grid_thw']
    offsets = [0] + grids.prod(-1).cumsum(0).tolist()
    for start in range(0, len(grids), config.batch_images):
        end = min(start + config.batch_images, len(grids))
        grid = grids[start:end].to('cuda')
        pixels = batch['pixel_values'][offsets[start]:offsets[end]]
        pixels = pixels.to('cuda', dtype=torch.bfloat16)
        with torch.inference_mode():
            result = model(pixels, grid_thw=grid).pooler_output
        counts = (grid.prod(-1) // model.config.spatial_merge_size**2).tolist()
        output.extend(value.float().mean(0).cpu().numpy()
                      for value in torch.split(result, counts))
    return np.stack(output).astype('float16')


def extract_vision(config: VisionConfig = VisionConfig()) -> None:
    torch.set_num_threads(1)
    begin = time.monotonic()
    model, processor, hashes = load_vision()
    protocol = {**config.__dict__, 'model_weight_sha256': hashes,
                'image_policy': 'same fixed per-clip FOV as B1, no language or LoRA',
                'temporal_rgb': 'R previous G center B next, radius=round(span/16) minimum1'}
    path = ROOT / 'outputs/v4_p01/vision_protocol.json'
    if path.exists():
        assert read_json(path) == protocol
    else:
        atomic_json(path, protocol)
    clips = sorted(frozen_clips(), key=lambda clip: (clip.video_id, clip.start))
    pending = [clip for clip in clips if any(
        not cache_valid(clip, kind, protocol) for kind in ('gray16', 'trgb8')
    )]
    stage_clips = pending[:1000]
    completed_before = len(clips) - len(pending)
    extracted = 0
    with ThreadPoolExecutor(max_workers=4) as executor:
        iterator = iter(stage_clips)
        futures = deque()
        for clip in list(stage_clips[:4]):
            next(iterator)
            futures.append((clip, executor.submit(prepare, clip, processor, config)))
        while futures:
            clip, future = futures.popleft()
            record, batch, indices = future.result()
            following = next(iterator, None)
            if following is not None:
                futures.append((following, executor.submit(prepare, following, processor, config)))
            encoded = encode(model, batch, config)[indices]
            for kind, array in [('gray16', encoded[:16]), ('trgb8', encoded[16:])]:
                assert array.shape == (16 if kind == 'gray16' else 8, 2560)
                assert np.isfinite(array).all()
                save_array(clip, kind, array, {'protocol': protocol, 'fov': record['fov']})
            extracted += 1
            if extracted % 25 == 0 or extracted == len(stage_clips):
                torch.cuda.synchronize()
                elapsed = time.monotonic() - begin
                atomic_json(ROOT / 'outputs/v4_p01/vision_progress.json', {
                    'extracted_this_stage': extracted, 'total': len(clips),
                    'completed_total': completed_before + extracted,
                    'elapsed_seconds': elapsed, 'seconds_per_clip': elapsed / extracted,
                    'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
                    'updated_unix': time.time()
                })
                print(f'vision {completed_before + extracted}/{len(clips)} '
                      f'stage_elapsed={elapsed:.1f}', flush=True)
    torch.cuda.synchronize()
    complete = all(paths(clip, kind)[1].exists()
                   for clip in clips for kind in ('gray16', 'trgb8'))
    audit_path = 'vision_audit.json' if complete else 'vision_shard_audit.json'
    atomic_json(ROOT / 'outputs/v4_p01' / audit_path, {
        'complete': complete, 'extracted_this_stage': extracted,
        'clips': len(clips), 'arrays': len(clips) * 2,
        'seconds_this_stage': time.monotonic() - begin,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(), 'protocol': protocol,
        'caveat': 'Visual-only spatial pooling probe, not native temporal video encoder. '
                  'TemporalRGB uses up to24 source observations vs16 grayscale observations.'
    })
    del model
    torch.cuda.empty_cache()
